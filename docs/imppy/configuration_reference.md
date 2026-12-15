# Configuration reference

<a id="navigation"></a>
<a id="terms-used-in-this-manual"></a>

- **Set up a case** — [input pair](#prepare-an-input), [driver options](#driver-options),
  [model choices](#choosing-a-model-path), [cost](#execution-and-cost), [custom mesh](#supply-a-mesh).
- **Look up a setting** — [parameters by section](#parameters-by-section),
  [template locations](configuration_index.md#input-field-index),
  [environment overrides](#environment-overrides), [glossary](concepts.md#glossary).
- **Check a configuration** — [compatibility](configuration_index.md#compatibility-and-activation),
  [numeric constraints](#cross-parameter-checks), [safeguards](#changing-safeguards-deliberately).
- **Use Python** — [script and coupling examples](python_api.md),
  [solver and output calls](#python-api-and-execution-flow).

## Writing a case

### Prepare an input

The driver reads two different files as one configuration. Start with an
[example pair](../../demo/imppy/README.md) or copy the
[standard](../../demo/imppy/config.template.json) and
[advanced](../../demo/imppy/config.advanced.template.json) templates.
Run these commands from the checkout root to check the pair without meshing.

```sh
cp demo/imppy/config.template.json case.json
cp demo/imppy/config.advanced.template.json case.advanced.json
python -B -m imppy.tools.dump_config --config case.json --advanced-config case.advanced.json
```

`dump_config` prints the resolved settings, including environment overrides.
Omit both paths to inspect the defaults in the current environment.
The dump and `run_setup.json` use [internal names](configuration_index.md#input-names-and-the-library-api).
For example, `execution.threads` becomes `output.threads` and `benchmark.case`
becomes the boolean `scenario.taylor`. Edit the input pair. Neither the
dump nor the [internal defaults](../../imppy/config_defaults.json) is a valid
input template.

- Both paths are required by the driver. Use `{}` for an empty advanced file.
- A section can span files. Define each field only once, even if the second
  value is identical or `null`. For example, put `model.thermal.enable` in
  the standard file and `model.thermal.beta` in the advanced file.
- JSON accepts `//` and `/* */` comments here. Omit trailing commas.
  Names starting with `_` are metadata.
- Write switches as `true` or `false`. Numbers must be finite and unquoted.
  Integer fields require integer literals such as `4`. Both `true` and
  `4.0` fail that check.
- Use SI units unless the field specifies otherwise.

The templates run in serial with `execution.threads=4`. Make sure you have
four CPUs available or reduce the thread count, even with Python kernels.
See [Run a case](running.md#run-a-case) or [MPI execution](running.md#mpi-execution).

### Defaults, presets and null

Tables show **base library defaults**. An omitted field inherits its default
or selected preset. Explicit non-null values take precedence over presets.
[Environment overrides and forced mode values](#environment-overrides)
can change the result again.

Only some fields accept `null`. Its effect depends on the field.

| Field                                                                                                                                                | Meaning of `null`                                                                                                               |
| ---------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| [Projectile preset fields](#projectile-presets), impact `x0` and `y0`, [material cards](#materials), [assembly profile fields](#assembly-dimensions) | Inherit the preset or default. For example, `geometry.bullet.radius` follows `geometry.bullet.preset` unless you give a radius. |
| `execution.use_cpp`                                                                                                                                  | Select Python kernels in serial and native kernels under MPI. MPI rejects explicit `false`.                                     |
| `time.contact_cfl`                                                                                                                                   | Keep contact active and use the assembled stiffness and damping rows.                                                           |
| `time.dt_composite.work_residual_limit`                                                                                                              | Derive the limit from initial kinetic energy when the [controller](#time) is on.                                                |
| `geometry.impact.bullets`                                                                                                                            | Use one instance at the fallback coordinates.                                                                                   |
| `mesh.refinement.zones`                                                                                                                              | Use each instance's [refinement zone](#several-projectiles).                                                                    |
| `erosion.geometric.erode_folded_bullet_cells`                                                                                                        | Follow the [projectile-fold rule](#projectile-fold-rule).                                                                       |
| `execution.gc.refreeze_steps`                                                                                                                        | No collection interval. All [GC modes](#execution) except `freeze_periodic` require `null`.                                     |

### Driver options

Run `python -B -m imppy --help` for the driver's option list.

| Driver option            | Required | Meaning                                                                                                                                                                          |
| ------------------------ | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--config PATH`          | yes      | Standard input file.                                                                                                                                                             |
| `--advanced-config PATH` | yes      | Advanced input file.                                                                                                                                                             |
| `--output DIR`           | yes      | Result directory that does not yet exist. With source archiving enabled, choose a path outside the `imppy/` package.                                                             |
| `--mesh PATH`            | no       | Read a [tagged Gmsh mesh](#supply-a-mesh). Omit to generate the configured geometry.                                                                                             |
| `--mesh-size METRES`     | no       | Override `mesh.plate.h_outer_factor` with an absolute far-field target size. Keeps local refinement. Incompatible with `--mesh`.                                                 |
| `--maximum-dt SECONDS`   | no       | Add an upper bound on the step size.                                                                                                                                             |
| `--fixed-boundary NAMES` | no       | Replace the configured clamp with a surface group or a union. Quote unions in the shell, e.g. `--fixed-boundary 'left\|right'`.                                                  |
| `--bushing-loads`        | no       | Record assembly loads and motion in [`bushing_loads.npz`](output.md#bushing-load-file). Requires an assembly with unconstrained bushing nodes and the same option on every rank. |
| `--wall-limit SECONDS`   | no       | Stop all ranks at the next step boundary after this [wall time](running.md#time-limits-and-stops), including setup.                                                              |
| `--traceback`            | no       | Print the Python traceback on configuration rejection.                                                                                                                           |

Size and time arguments must be finite and positive. Empty mesh paths and
boundary names are invalid. To reproduce a run, read `command_line` alongside
`config` in [`run_setup.json`](output.md#run-setup-keys).

### Choosing a model path

Choose the integration, stabilization, distortion control (DC) and removal
rules together. They affect the response as well as the cost.

#### The starting path

The templates and library defaults share these settings. The
[Al2024 and Armox pairs](../../demo/imppy/README.md) also use native MPI.

| Default settings                                                                                                        | What happens                                                                                                                                 |
| ----------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `model.constitutive_model="hypo"`, `model.stress_rate="gn"`                                                             | Hypoelastic J2 plasticity with the Green–Naghdi stress rate.                                                                                 |
| `model.irs_order=1`, `regularization.hourglass_control="off"`                                                           | 8 material points per HEX8, 6 per WEDGE6 and 1 per TET4.                                                                                     |
| `distortion.dc_mode="off"`, `distortion.dc_cell=false`, `distortion.corner_force.enable=false`                          | Geometry checks remain active without a DC solve.                                                                                            |
| `model.damage.enable=true`, `model.damage.bullet=false`                                                                 | Damage develops in the target only.                                                                                                          |
| `erosion.element_deletion.enable=true`, `erosion.element_deletion.min_failed_points=1`                                  | Target cells are deleted at the first failed material point.                                                                                 |
| `erosion.collapse_deletion.enable=true`, `erosion.collapse_deletion.bodies="both"`                                      | Collapsed cells are removed from either body.                                                                                                |
| `erosion.geometric.enable=true`, `erosion.geometric.bodies="plate"`, `erosion.geometric.erode_folded_bullet_cells=null` | Geometric removal applies to the target. The automatic rule also removes [confirmed projectile folds](#projectile-fold-rule).                |
| `contact.role="bullet_slave"`, `contact.friction.mu=0.3`, `contact.damping_ratio=0`                                     | Projectile nodes act against target faces. Check [penalty sensitivity](#choose-the-penalty-multiplier) for each mesh, material and geometry. |
| `regularization.bulk_visc.enable=true`, `model.thermal.enable=false`                                                    | Volumetric damping without plastic heating.                                                                                                  |

Numerical removal can delete unfailed material. It changes energy and
contact surfaces. [Orphan-node treatment](#erosion) determines the remaining
inertia. A card with no fracture model, such as `B32APICORE` in the shipped
impact examples, stays elastoplastic but still permits numerical removal.

#### Alternatives

These changes start from the template settings. Check
[compatibility](configuration_index.md#compatibility-and-activation) and
compare work terms and response histories after each change.

| Alternative                   | Change from the template                                                                                                                                                             | Trade-off                                                                                                                                                                                               |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Whole-cell correction         | Set `distortion.dc_mode="impulse"`, `distortion.dc_cell=true` and `distortion.dc_bodies="both"`. Set `erosion.collapse_deletion.enable=false` and `erosion.geometric.enable=false`.  | Corrects velocities while keeping target damage deletion. More active constraints increase cost. The run stops if the bounded solve finds no admissible correction.                                     |
| Target-only correction        | Set `distortion.dc_mode="impulse"`, `distortion.dc_cell=true`, `distortion.dc_bodies="plate"` and `erosion.geometric.bodies="bullet"`. Set `erosion.collapse_deletion.enable=false`. | Corrects target cells and removes distorted projectile cells.                                                                                                                                           |
| One-point integration         | Set `model.irs_order=0` and `execution.use_cpp=true`. HEX8 and WEDGE6 need [hourglass control](#regularization). TET4 has no hourglass modes.                                        | Fewer integration points, but stabilization costs work and can shorten the step. Check the [coupled modes](theory.md#hourglass-stabilization) for `physical` and the model restrictions for `material`. |
| Higher integration or `hyper` | Set `model.irs_order=2` or `model.constitutive_model="hyper"`.                                                                                                                       | Compare material work and step counts. A different stiffness bound can shorten the step.                                                                                                                |

### Execution and cost

Use native kernels for larger serial cases. [MPI](running.md#mpi-execution)
needs at least three ranks. More cells and refinement regions increase setup
and step costs. More workers help while the load stays balanced and
communication costs stay low.

To estimate runtime, set `IMPY_TEND` in seconds for a short run that includes
contact. Read initialization and loop times separately in
[`run_status.json`](output.md#run-status). Estimate the remaining steps from
recent accepted step sizes, excluding the final clipped interval. Multiply
by the measured loop time per step. Contact, correction, removal and step
size can all change that estimate. Increasing `output.mon_every` saves
observation work at the cost of fewer samples.

### Supply a mesh

Use `--mesh PATH` for a tagged Gmsh mesh. The importer keeps the coordinates
as supplied, without scaling, translation or rotation.

1. Write MSH 4.1 with conforming [HEX8, WEDGE6 or TET4 cells](theory.md#integration-over-the-cell).
   Higher-order cells, hanging nodes and interfaces where one quadrilateral
   meets two triangles are unsupported.
2. Use metres. Place the impact face at z=0 and the other body below it.
   Check the initial gap. The onset offset leaves initial overlaps unloaded.
3. Share Gmsh nodes across bonded interfaces. Give contacting bodies distinct
   nodes even at coincident coordinates.
4. Assign each volume entity exactly one material group. Use unambiguous
   physical group names. Names select material cards and supports,
   independently of numeric tags. Arbitrary labels cannot add material cards.

| Group                            | Kind    | Role                                                                                                     |
| -------------------------------- | ------- | -------------------------------------------------------------------------------------------------------- |
| `plate`                          | volume  | Target region using the target card.                                                                     |
| `bullet`                         | volume  | Projectile region using the projectile card.                                                             |
| `flange`, `shaft`                | volume  | Additional target regions for `geometry.target="assembly"`.                                              |
| `projectile_instance_<n>`        | volume  | Additional group for instance index n ≥ 0. Only `bullet` entities can belong to it.                      |
| `left`, `right`, `front`, `back` | surface | Default plate clamp. Generated faces lie at x = −lx/2, x = +lx/2, y = +ly/2 and y = −ly/2, respectively. |
| `bottom`                         | surface | Plate impact face at z=0. Taylor mode also fixes it.                                                     |
| `top`                            | surface | Generated plate face at z=`geometry.plate.thickness`.                                                    |
| `lateral`                        | surface | Default assembly clamp.                                                                                  |
| `bottom_outer`                   | surface | Assembly impact face.                                                                                    |

Provide the surfaces named by the configured clamp or `--fixed-boundary`.
Contact uses the actual volume boundary. Surface labels alone cannot
create a contact interface.

For multiple instances, label every projectile cell with the corresponding
`projectile_instance_<n>` group **in addition to** its material group.
The [instance list](#several-projectiles) sets the orientations. Initial
velocity equals `scenario.v_bullet` times the normalized rear-to-tip axis
(+z at zero tilt). Changing an axis changes that velocity while leaving the
imported coordinates fixed.

With `--mesh`, CAD shape and sizing controls no longer generate cells.
Material cards, target, contact, supports, integration, probes, controls and
output still apply. Match geometry and probe dimensions to the mesh.
The reference plate probe must contain material points.

At import, IMPPY derives the geometry and stability scales from the cells.
Every reference map must be positive. IMPPY rejects unresolved, degenerate
or sign-changing maps without attempting to relabel vertices.

### Changing safeguards deliberately

Before changing a setting, identify the [stop or reporting flag](output.md#errors-and-first-actions).
Compare short runs with one change at a time.

| Settings                                                             | What to check                                                                                                                                                                                                                                                                                        |
| -------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Mesh, integration, hourglass control                                 | Refine the mesh or quadrature to resolve bending, localization and contact geometry. Check stabilization work and the response.                                                                                                                                                                      |
| `time.cfl_safety`, `time.contact_cfl`, `step_growth`, `--maximum-dt` | Compare work terms and response at smaller steps. Keep the operator checks and verify resolution before increasing the step.                                                                                                                                                                         |
| `time.dt_min_factor`                                                 | Identify which geometry or operator drives the step below its floor.                                                                                                                                                                                                                                 |
| `limits.report.*`                                                    | Inspect the measured maximum and sample coverage. Changing thresholds only affects reporting. Crossing an advisory `validity_*` threshold never stops a run.                                                                                                                                         |
| Contact `kn_beta`, friction, damping                                 | Test penalty and time-step sensitivity separately. Damping changes the law and cannot fix an incorrect or missing contact surface.                                                                                                                                                                   |
| Point and cell abort limits, subdivision depth                       | Check cell shape and map conditioning. Extra depth can resolve more cells at a cost. Weaker margins accept less reliable cells.                                                                                                                                                                      |
| Removal and orphan treatment                                         | Inspect deleted mass, energy, momentum and the exposed surface. Removing unfailed material or retaining inertia changes the model.                                                                                                                                                                   |
| DC, barrier and corner parameters                                    | Compare active constraints, control work, geometry and response. Disabling DC can expose folds.                                                                                                                                                                                                      |
| Iteration limits and tolerances                                      | Raise the limit only if a well-conditioned solve needs more work. Looser tolerances change numerical error. No budget guarantees an admissible cell.                                                                                                                                                 |
| [DC execution switches](#distortion)                                 | For expensive whole-cell correction, compare `fast_rows` and `scan_prefilter`. Try `colour_deferred_completion` for frequent MPI colour collectives and `coarse_persistent_worker` for frequent coarse proposals. Compare `timing.mean_loop_ms_per_accepted_increment` with and without each switch. |

## Parameters by section

| Find settings for         | Input sections                                                                                  |
| ------------------------- | ----------------------------------------------------------------------------------------------- |
| Case and geometry         | [`scenario`](#scenario) · [`benchmark`](#benchmark) · [`geometry`](#geometry) · [`mesh`](#mesh) |
| Materials and integration | [`model`](#model) · [`materials`](#materials) · [`regularization`](#regularization)             |
| Contact and removal       | [`contact`](#contact) · [`erosion`](#erosion)                                                   |
| Time and limits           | [`time`](#time) · [`limits`](#limits)                                                           |
| Distortion and solvers    | [`distortion`](#distortion) · [`solvers`](#solvers)                                             |
| Execution and MPI         | [`execution`](#execution) · [`parallel`](#parallel)                                             |
| Output and diagnostics    | [`output`](#output) · [`debug`](#debug)                                                         |

Defaults precede [presets and overrides](#defaults-presets-and-null).
**Reference only** fields are valid inputs omitted by both templates.
The [public field map](../../imppy/config_public.json) defines the names and
the [loader](../../imppy/config.py) validates them.

### `model`

| Parameter                            | Default   | Meaning                                                                                                                                                                                                                                                                           |
| ------------------------------------ | --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model.irs_order`                    | `1`       | `0` one-point, `1` standard, `2` higher quadrature. Displacement degree and mass integration stay fixed ([point counts](theory.md#integration-over-the-cell)). One-point needs native kernels and, on HEX8 or WEDGE6, hourglass control.                                          |
| `model.constitutive_model`           | `"hypo"`  | `hypo` uses objective-rate J2 plasticity. `hyper` uses multiplicative elastoplasticity. They share Johnson–Cook strength and damage but differ in [stored energy and pressure](theory.md#constitutive-update).                                                                    |
| `model.stress_rate`                  | `"gn"`    | [Stress transport](theory.md#objective-trial-stress) for `hypo` is Green–Naghdi (`gn`) or Jaumann (`jaumann`). `hyper` ignores it.                                                                                                                                                |
| `model.thermal.enable`               | `false`   | Level 1 adds adiabatic heating. Johnson–Cook strength and damage use the accepted temperature at the start of each step.                                                                                                                                                          |
| `model.thermal.dilatation`           | `false`   | Level 2 adds [thermal expansion](theory.md#strength-return-and-pressure). Requires heating enabled and `thermal.alpha` on both cards.                                                                                                                                             |
| `model.thermal.beta`                 | `1.0`     | Fraction of the plastic work deposited as heat, in [0,1]. Thermal expansion also allows a reversible exchange of energy ([thermal evolution](theory.md#thermal-evolution)).                                                                                                       |
| `model.thermal.damage_heat_fraction` | `0.0`     | Fraction of the released damage energy converted to heat, in [0,1]. It acts only with damage enabled.                                                                                                                                                                             |
| `model.thermal.theta_max`            | `0.99`    | Homologous temperature cap in (0,1) for Johnson–Cook thermal softening. With `m=0` the factor stays one. Raw temperature triggers melt.                                                                                                                                           |
| `model.thermal.melt_treatment`       | `"abort"` | `abort` stops the run at melt. `damage` applies the [degradation surrogate](#melt-handling) to eligible points.                                                                                                                                                                   |
| `model.damage.enable`                | `true`    | Both models use [Johnson–Cook initiation and fracture-energy evolution](theory.md#damage-and-material-removal). At least one damage-enabled deformable body needs a [complete card](#material-card-catalogue).                                                                    |
| `model.damage.bullet`                | `false`   | Enable projectile damage under `model.damage.enable`. With `false`, the deformable projectile stays elastoplastic without initiation, damage evolution, damage-driven deletion or a fracture-energy requirement. `model_scope` records `BULLET_DAMAGE_DISABLED_BY_CONFIGURATION`. |

The default `WELDOX460E` card lacks fracture energy. Enabling projectile
damage with this card fails validation for a deformable projectile. Keep
`model.damage.bullet=false` or choose a complete card or one explicitly
declaring no fracture model.

#### Thermal evolution

Heating needs positive `Troom` and `Cp` on both material cards. IMPPY
validates thermal coefficients even while heating is off. Only active
thermal points use them.

#### Melt handling

When a point reaches its card's `Tmelt`, `abort` rejects the step and stops
the run. The [`damage` surrogate](theory.md#melt-as-damage) raises solid
degradation to 1 with element deletion enabled or 0.99 otherwise. The
deletion rule still decides whether to remove the cell.

With heating on, `damage` requires `model.damage.enable=true` and complete
fracture cards for every thermally evolving body. An evolving projectile
also needs `model.damage.bullet=true`. A rigid projectile is exempt, as is
a Taylor anvil with expansion disabled or zero `thermal.alpha`. If an
ineligible active point reaches melt, the step fails and the run stops.

### `time`

| Parameter                               | Default | Meaning                                                                                                                                                                                                                                                                                                                                                |
| --------------------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `time.t_end`                            | `5e-05` | Positive simulation end time in seconds.                                                                                                                                                                                                                                                                                                               |
| `time.cfl_safety`                       | `0.9`   | Effective CFL safety factor, in (0,1). The coupled material/contact step stability condition uses `(2*CFL)^2`.                                                                                                                                                                                                                                         |
| `time.contact_cfl`                      | `null`  | `null` uses assembled contact stiffness and damping rows, with `cfl_safety` at startup. A value in (0,1] adds pair and bulk-viscosity wave limits.                                                                                                                                                                                                     |
| `time.step_growth`                      | `true`  | After a reduction, allow a [return toward the first accepted step](theory.md#the-explicit-increment) if the current ceiling permits it. The amplification budget starts at `1/(1-CFL^2)`. Its remaining balance can shorten the last return. Mass or activity changes cancel pending returns without refilling the budget. `false` prevents increases. |
| `time.dt_min_factor`                    | `0.01`  | Minimum fraction of `initial_dt`, in (0,1]. A step below the floor stops the run before clipping to the end time.                                                                                                                                                                                                                                      |
| `time.plastic_adaptive_dt.enable`       | `false` | Use the previous step's largest equivalent plastic strain increment to limit the next step. Activates `tol` and `reduce_min`.                                                                                                                                                                                                                          |
| `time.plastic_adaptive_dt.tol`          | `0.001` | Positive absolute tolerance on the plastic increment per step (dimensionless).                                                                                                                                                                                                                                                                         |
| `time.plastic_adaptive_dt.reduce_min`   | `0.05`  | Smallest reduction factor of one adaptive shrink, in (0,1] (dimensionless).                                                                                                                                                                                                                                                                            |
| `time.dt_composite.enable`              | `false` | Limit the step by extrapolating the smoothed rate of the work residual at closed time levels (`work_balance_residual_max`, J) to `t_end`. Reaching the limit stops the run with `work residual limit reached`. This controls work balance without bounding local truncation error.                                                                     |
| `time.dt_composite.work_residual_limit` | `null`  | Positive joule limit used only with the composite controller. `null` applies the fixed formula `0.8*max(0.02*initial_kinetic_energy,0.5 J)`.                                                                                                                                                                                                           |

#### How the step is selected

**Step floor.** At setup, `initial_dt` is the minimum of the actual mesh's
reference-wave interval, startup contact limit and optional `--maximum-dt`.
The floor `time.dt_min_factor * initial_dt` stays fixed. IMPPY computes
`mesh.target_dt_impact` and `mesh.target_dt_far` before meshing as sizing
estimates.

**The step check.** Let $`\gamma`$ be the dimensionless safety factor
`time.cfl_safety`, with $`0\lt \gamma\lt 1`$. In either `time.contact_cfl`
mode, the current operators must satisfy $`qL+2hP\le(2\gamma)^2`$, where
$`h=(\Delta t_{n-1}+\Delta t_n)/2`$ and $`q=h\Delta t_n`$. Here $`L`$
collects the element, the selected barrier or corner-force, and the contact
comparison contributions, in s⁻². $`P`$ collects the numerical and contact
damping rates, in s⁻¹. The equal-step stability condition
$`\Delta t_n^2L+2\Delta t_nP\le(2\gamma)^2`$ applies as well at startup, when
step growth is enabled, or when a damping rate is positive.

**The contact-only reference.** A separate reference interval $`\tau_c`$
describes contact alone. It solves $`\tau_c^2L_c+2\tau_cP_c=4`$ on the
current free nodal coordinates, without the material and distortion
contributions. For nonnegative comparison contributions, the equal-step
stability condition implies $`\Delta t_n/\tau_c\le\gamma`$, and
$`\Delta t_n/\tau_c\le\gamma^2`$ when $`L_c=0`$ and $`P_c\gt 0`$.

The previous interval is not checked against rows that are newly created at
the current configuration, so the accepted ratio
$`r_n=\max(\Delta t_{n-1},\Delta t_n)/\tau_c`$ can exceed `time.cfl_safety`.
A measured $`r_n`$ above `limits.report.stability_contact_cfl_max` sets a
reporting flag and leaves step selection unchanged
([run status](output.md#run-status)).

### `scenario`

| Parameter                             | Default | Meaning                                                                                                       |
| ------------------------------------- | ------- | ------------------------------------------------------------------------------------------------------------- |
| `scenario.v_bullet`                   | `500.0` | Positive speed along the projectile axis, in m/s.                                                             |
| `scenario.rigid_bullet.enable`        | `false` | Project nodal velocities onto rigid-body motion. Requires one projectile in serial outside Taylor mode.       |
| `scenario.rigid_bullet.mass_override` | `0.0`   | Positive rigid-body point mass in kg. Zero uses the assembled mesh mass. Deformable projectiles require zero. |
| `scenario.rigid_bullet.kin_contact`   | `true`  | Velocity-level contact arrest in rigid mode only.                                                             |

### `benchmark`

| Parameter        | Default  | Meaning                                                 |
| ---------------- | -------- | ------------------------------------------------------- |
| `benchmark.case` | `"none"` | `"taylor"` selects the Taylor-bar mode described below. |

#### Taylor cross-check

Taylor mode forces a flat nose and friction coefficient 0.05, even after
[environment overrides](#environment-overrides). It fixes the elastic
anvil's sides and struck face (`bottom`) unless `--fixed-boundary` replaces
those supports.

- Use one deformable bar, a plate target and a mesh, dimensions and end time
  specific to the cross-check. Omit `materials.plate`, use `null` or specify
  `"TAYLOR_PLATE"`. Other target cards are rejected.
- Set `erosion.geometric.enable=false`.
- The anvil has no fracture model. Disable both `model.damage.enable` and
  `erosion.element_deletion.enable`, or enable damage on the bar with a
  complete fracture card. The default damage settings fail here.

Check anvil displacement and velocity against the rigid-wall assumption.
Review `SAMPLED_ENERGY_DRIFT_LIMIT_EXCEEDED` and
`WORK_BALANCE_RESIDUAL_LIMIT_EXCEEDED` in the
[completion assessments](output.md#assessments-at-completion). Compare bar
shortening only for matching geometry, material, mesh and measurement time.
For the method see Wilkins–Guinan, _Impact of cylinders on a rigid boundary_,
[J. Appl. Phys. 44, 1200–1206 (1973)](https://doi.org/10.1063/1.1662328).

### `geometry`

Generated targets are centred in x and y with the first impact face at
z=0. The projectile starts below it and moves along its rear-to-tip axis.
[Imported meshes](#supply-a-mesh) keep their original coordinates.

| Parameter                                                            | Default                                                         | Meaning                                                                                                                                                                                                                                              |
| -------------------------------------------------------------------- | --------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `geometry.target`                                                    | `"plate"`                                                       | A single plate, or a bonded `"assembly"`. With the default post centres and profile flange radii, an assembly needs both plate sides to exceed 0.090 m for `two_flange` or 0.095 m for `four_flange`, so the default 0.08 × 0.1 m plate is rejected. |
| `geometry.plate.lx`, `geometry.plate.ly`, `geometry.plate.thickness` | `0.08`, `0.1`, `0.004`                                          | Positive target extents and thickness in metres.                                                                                                                                                                                                     |
| `geometry.bullet.preset`                                             | `"legacy"`                                                      | Select the hemispherical `legacy` or conical `b32core` [preset](#projectile-presets).                                                                                                                                                                |
| `geometry.bullet.radius`, `geometry.bullet.length`                   | `0.005`, `0.0219`                                               | Positive radius and cylinder length in metres. Both follow the preset when omitted or `null`.                                                                                                                                                        |
| `geometry.bullet.nose_type`                                          | `"hemi"`                                                        | `hemi` or `cone`, inherited from the preset when omitted or `null`.                                                                                                                                                                                  |
| `geometry.bullet.nose_length`, `geometry.bullet.tip_radius`          | `null`, `null`                                                  | Cone length and truncated-cone tip radius in metres. A cone needs `nose_length>0` and `0<tip_radius<radius`.                                                                                                                                         |
| `geometry.bullet.tip_truncation`                                     | `0.00015`                                                       | Hemispherical truncation in metres, nonnegative and strictly below the radius. Unused for cones and Taylor geometry.                                                                                                                                 |
| `geometry.impact.x0`, `geometry.impact.y0`                           | `0`, `0`                                                        | x and y position of a single projectile, in metres. Explicit values cannot accompany `geometry.impact.bullets`.                                                                                                                                      |
| `geometry.impact.tip_z`, `geometry.impact.tilt_deg`                  | `-0.0001`, `0`                                                  | Fallback tip standoff in metres, negative (below the impact face), and signed tilt from +z in degrees. A tilted projectile keeps the standoff at its highest vertex.                                                                                 |
| `geometry.impact.bullets`                                            | `null`                                                          | `null` gives one projectile at the fallback coordinates. Otherwise a nonempty list of instances ([schema](#several-projectiles)).                                                                                                                    |
| `geometry.assembly.bushing_profile`                                  | `"two_flange"`                                                  | `two_flange` is a bonded two-flange stack. `four_flange` has four stepped flanges, with the plates placed by `plate_seating`.                                                                                                                        |
| `geometry.assembly.plate_seating`                                    | `"centered"`                                                    | `four_flange` only. Omitted or `null` selects `end_faces`, bonding solid plates to the outer end disks. `centered` and `inner_flange` hold holed plates within the gaps.                                                                             |
| `geometry.assembly.flange_radius`                                    | `0.01`                                                          | Positive flange radius in metres.                                                                                                                                                                                                                    |
| `geometry.assembly.shaft_radius`                                     | `0.004`                                                         | Positive post radius in metres, smaller than the flange radius.                                                                                                                                                                                      |
| `geometry.assembly.flange_thickness`                                 | `0.004`                                                         | Positive thickness of each flange in metres.                                                                                                                                                                                                         |
| `geometry.assembly.shaft_length`                                     | `0.015`                                                         | Positive clear shaft length between the two flanges, or between the two inner flanges under `four_flange`, in metres.                                                                                                                                |
| `geometry.assembly.flange_pair_gap`                                  | `0.005`                                                         | Positive gap within each `four_flange` end pair in metres. For `centered` and `inner_flange`, plate thickness must fit within this gap.                                                                                                              |
| `geometry.assembly.centers`                                          | `[[0.035,0.035],[0.035,-0.035],[-0.035,-0.035],[-0.035,0.035]]` | Nonempty list of absolute, finite `[x, y]` post centres in metres.                                                                                                                                                                                   |

#### Several projectiles

Each entry in `geometry.impact.bullets` shares the same shape, material
and speed. Multiple instances must be deformable, outside Taylor mode,
with nonoverlapping initial bounding cylinders. Keep instances separate
throughout the run because IMPPY models no contact between them.

| Key                    | Required | Meaning                                                                                                                                                                            |
| ---------------------- | -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `x`, `y`               | yes      | Finite numeric position of the instance.                                                                                                                                           |
| `z`                    | no       | Negative tip standoff in metres, inherited from `geometry.impact.tip_z`.                                                                                                           |
| `tilt_deg`             | no       | Tilt in degrees, inherited from the global tilt.                                                                                                                                   |
| `azimuth_deg`          | no       | Azimuth in degrees from +x toward +y. Defaults to zero.                                                                                                                            |
| `r_factor`, `h_factor` | no       | In-plane target refinement radius and size, as multiples of `geometry.bullet.radius`. The defaults are `r_factor=2.5` and `h_factor=0.2`, and `0 < h_factor < r_factor` must hold. |

With `mesh.refinement.zones=null`, each instance supplies a zone. The
default size is one fifth of the projectile radius. Explicit zones must
contain exactly `x`, `y`, `r_factor` and `h_factor` with the same units and
inequality as above. Cover every instance's x,y position with at least one
zone. Zones can overlap. Actual edge sizes may differ from the request.

Refinement changes nodal masses, contact stiffness and the fixed
[step floor](#how-the-step-is-selected). The startup step is bounded by
element stiffness and by `time.cfl_safety` × shortest vertex distance
on any deformable body / `c_wave`. With a rigid projectile the wave speed
is the plate's.

This example places two instances in one zone.

```json
{
  "geometry": {
    "impact": {
      "bullets": [
        { "x": -0.006, "y": 0, "z": -0.0001 },
        { "x": 0.006, "y": 0, "z": -0.0001, "tilt_deg": 5, "azimuth_deg": 90 }
      ]
    }
  },
  "mesh": {
    "refinement": {
      "zones": [{ "x": 0, "y": 0, "r_factor": 6, "h_factor": 0.2 }]
    }
  }
}
```

Use it as the standard input with `{}` in the advanced file. To merge it
into another pair, omit `geometry.impact.x0` and `y0` or set them to `null`.

#### Projectile presets

Omitted or `null` values inherit these settings.

| Projectile preset |   Radius | Cylinder length | Nose   |    Cone length |     Tip radius | Projectile card |
| ----------------- | -------: | --------------: | ------ | -------------: | -------------: | --------------- |
| `legacy`          |  0.005 m |        0.0219 m | `hemi` | not applicable | not applicable | WELDOX460E      |
| `b32core`         | 0.0031 m |        0.0202 m | `cone` |        0.008 m |       0.0006 m | B32APICORE      |

Presets leave the target dimensions unchanged. Each impact point with
its radius must fit strictly inside the plate. Assembly flanges must also
fit strictly inside the plate and remain separated.

#### Assembly dimensions

With `geometry.target="assembly"`, omitted or `null` profile fields inherit
these values. `flange_pair_gap` takes an ordinary numeric default.

| Inherited value                                        | `two_flange`      | `four_flange`                   |
| ------------------------------------------------------ | ----------------- | ------------------------------- |
| Plate seating (`plate_seating`)                        | ignored           | `end_faces`                     |
| Flange radius                                          | 0.010 m           | 0.0125 m                        |
| Shaft radius / clear shaft length                      | 0.004 m / 0.015 m | 0.004 m / 0.015 m               |
| Flange thickness                                       | 0.004 m           | 0.002 m                         |
| Flange / shaft layer counts (`nz_flange` / `nz_shaft`) | 2 / 3             | 4 / 15                          |
| Radial flange count (`n_flange`)                       | 10                | 17                              |
| End-pair clearance layers (`nz_pair_clearance`)        | ignored           | 5 with `end_faces`, otherwise 1 |
| Clear end-pair gap (`flange_pair_gap`)                 | ignored           | 0.005 m                         |

### `mesh`

Counts are positive integers. Refinement acts in-plane on the generated
target. See [assembly dimensions](#assembly-dimensions) for profile defaults.

| Parameter                                                             | Default       | Meaning                                                                                                                                                                       |
| --------------------------------------------------------------------- | ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `mesh.plate.nz`                                                       | `4`           | Uniform layers through plate thickness.                                                                                                                                       |
| `mesh.plate.h_outer_factor`                                           | `5`           | Positive far-field size divided by the plate thickness.                                                                                                                       |
| `mesh.plate.optimize_2d`                                              | `true`        | Optimize the generated target surface mesh.                                                                                                                                   |
| `mesh.bullet.ntheta`, `mesh.bullet.nr`                                | `12`, `3`     | Circumferential and radial divisions. Require `ntheta>=6`.                                                                                                                    |
| `mesh.bullet.nz_cyl`                                                  | `5`           | Layers along the cylinder.                                                                                                                                                    |
| `mesh.bullet.nz_nose`                                                 | `8`           | Nose levels including the shoulder. Require `nz_nose>=2`. Cone and truncated noses have `nz_nose-1` layers. Untruncated hemispheres have `nz_nose` layers ending at the apex. |
| `mesh.bullet.core_fraction`                                           | `0.4`         | Structured core size divided by projectile radius, in (0,1).                                                                                                                  |
| `mesh.refinement.zones`                                               | `null`        | `null` inherits each projectile's refinement. Otherwise a nonempty list that refines the target only ([schema](#several-projectiles)).                                        |
| `mesh.refinement.ring_radius_factor`, `mesh.refinement.ring_h_factor` | `1.25`, `1.5` | Positive transition-ring radius and size relative to the local zone radius and size. Assemblies require a radius factor above one.                                            |
| `mesh.assembly.nz_flange`                                             | `2`           | Layers through each flange.                                                                                                                                                   |
| `mesh.assembly.nz_shaft`                                              | `3`           | Layers along each shaft.                                                                                                                                                      |
| `mesh.assembly.nz_pair_clearance`                                     | `1`           | Layers per exposed `four_flange` end-pair shaft segment, spanning the full gap with `end_faces`.                                                                              |
| `mesh.assembly.n_shaft`                                               | `10`          | Shaft diameter divided by the local target element size.                                                                                                                      |
| `mesh.assembly.n_flange`                                              | `10`          | Twice the radial flange width divided by the local target size.                                                                                                               |

### `materials`

| Parameter                        | Default        | Meaning                                                                                                                              |
| -------------------------------- | -------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `materials.plate`                | `"AL2024-T3"`  | Card key in `plates`. `null` selects `AL2024-T3` or, in Taylor mode, `TAYLOR_PLATE`.                                                 |
| `materials.bullet`               | `"WELDOX460E"` | Card key in `bullets`. `null` follows the [projectile preset](#projectile-presets).                                                  |
| `materials.bullet_density_scale` | `1.0`          | Positive density multiplier applied before mass and wave speed calculations. Also affects viscosity, contact scales and step bounds. |

#### Material-card catalogue

[materials.json](../../imppy/materials.json) lists constants and sources
for every card. All shipped cards include thermal data.

- **Complete** cards provide initiation parameters and fracture energy.
  **Complete (proxy G_f)** marks a `derived-proxy` evolution energy only.
  Strength and initiation have separate sources.
- **Incomplete** cards provide initiation only. They fail validation on a
  damage-enabled deformable body.
- **None declared** means the card explicitly omits fracture. Such a card
  contributes no damage even with damage enabled.

| Key                    | Material                                     | Group  | Damage model         | Source / model                                                                                                                |
| ---------------------- | -------------------------------------------- | ------ | -------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `ABQREF-AL`            | Aluminium, reference input-deck constants    | plate  | None declared        | Declared input-deck constants                                                                                                 |
| `AL2024-T3`            | Aluminium alloy                              | plate  | Complete (proxy G_f) | Lesuer (2000), FAA report DOT/FAA/AR-00/25, DOI 10.2172/11977, Tables 7-8                                                     |
| `ARMOX500T`            | Armour steel                                 | plate  | Complete (proxy G_f) | Senthil (2015), thesis Table 2.7 and Iqbal et al. (2016), Int. J. Impact Eng. 96, 146–164, DOI 10.1016/j.ijimpeng.2016.05.017 |
| `ARMOX500T-ABQDECK`    | Armour steel, reference input-deck constants | plate  | Complete (proxy G_f) | Declared input-deck constants                                                                                                 |
| `TAYLOR_PLATE`         | Elastic anvil surrogate                      | plate  | None declared        | Elastic anvil for the prescribed rigid-wall boundary                                                                          |
| `B32APICORE`           | Hardened steel core                          | bullet | None declared        | Kilic et al. (2014), Mater. Des. 63, 427–438, Table 2, DOI 10.1016/j.matdes.2014.06.030                                       |
| `B32APICORE-MELTPROXY` | Hardened steel core (melt proxy)             | bullet | Complete (proxy G_f) | B32APICORE strength and thermal data with derived fracture proxy.                                                             |
| `APM2CORE`             | Hardened steel core                          | bullet | None declared        | Borvik, Dey and Clausen (2009), Int. J. Impact Eng. 36, 948–964, Tables 8/10, DOI 10.1016/j.ijimpeng.2008.12.003              |
| `WELDOX460E`           | Structural steel                             | bullet | Incomplete           | Borvik et al. (1999), Int. J. Impact Eng. 22(9-10) 855-886, DOI 10.1016/S0734-743X(99)00011-1                                 |

#### Add or select a material card

The CLI always reads [`imppy/materials.json`](../../imppy/materials.json)
from this checkout. Add a named entry under `plates` or `bullets` and use
its key in the input pair. Use separate checkouts for different definitions
of the same key.

| Card block         | Required declarations and units                                                                                                                                                                                                                                                                                                   |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Base material      | Nonempty `source`, finite `E>0` [Pa], `rho>0` [kg/m³] and `-1<nu<0.5`.                                                                                                                                                                                                                                                            |
| `jc_strength`      | `A>=0`, `B>=0` [Pa], `n>0`, `C>=0`, `m>=0`, `epsdot0>0` [s⁻¹], and `rate_law="johnson-cook-1983-clamped"`. Keep the complete fitted parameter set together with its rate and temperature convention.                                                                                                                              |
| `thermal`          | Finite `Tmelt>Troom` [K] even with heating off. Heating needs positive `Troom` and `Cp` [J/(kg·K)]. Expansion needs nonnegative `alpha` [K⁻¹]. Whenever `alpha` is given, supply `alpha_source` and `alpha_status` (`cited-calibration` or `declared-proxy`).                                                                     |
| Fracture disabled  | `jc_damage=null` and a nonempty `no_fracture_model` declaration, with no `damage_evolution` block.                                                                                                                                                                                                                                |
| `jc_damage`        | `D1`–`D5`, positive `epsdot0` [s⁻¹] and nonempty `source` and `domain`. The declared `convention` (`johnson-cook-1985` or `abaqus`) sets the D3 sign conversion. Match `rate_law` to the fit using `johnson-cook-1985-clamped`, `johnson-cook-1985-raw` or `borvik-2001-power`. The solver records `domain` without enforcing it. |
| `damage_evolution` | Softening requires `law="exponential-energy"`, finite `G_f>0` [J/m²], `status` (`cited-calibration` or `derived-proxy`) and nonempty `source`. Optional `applicability` must be nonempty if given.                                                                                                                                |
| Strain scope       | Use a positive `eqp_calibration_max` or `"unknown"` with `eqp_calibration_source` to report coverage. The separate `eqp_hardening_cap` changes the flow curve and can be null. A range inferred from this cap lacks measured calibration data.                                                                                    |

Prefix metadata with `_`. Other unknown keys fail validation. Check stress,
strain, rate, temperature and damage conventions against the cited source.

### `contact`

Nodal contact uses a normal penalty spring, optional approach damping
and Coulomb friction. Choose which boundary supplies the nodes.

| Role                         | Constrained nodes (slave) | Opposing faces (master)  |
| ---------------------------- | ------------------------- | ------------------------ |
| `"bullet_slave"` or `"auto"` | Projectile boundary       | Selected target boundary |
| `"plate_slave"`              | Selected target boundary  | Projectile boundary      |

Both directions work in serial and native MPI. `"both"` is invalid.
Changing the role changes spatial sampling and can change the response.
MPI ownership stays the same. Use `plate_slave` to resolve target-node
overlap. Either direction can miss face or edge crossings when no node
enters the other body ([model boundaries](theory.md#model-boundaries)).

#### Contact controls

| Parameter                            | Default          | Meaning                                                                                                                                                                                                                                                                                                              |
| ------------------------------------ | ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `contact.role`                       | `"bullet_slave"` | Sampling direction, as in the table above.                                                                                                                                                                                                                                                                           |
| `contact.kn_beta`                    | `1.0`            | Finite positive [multiplier](#choose-the-penalty-multiplier) $`\beta`$ for the element-derived nodal stiffness $`K_n`$ in N/m. $`K_n`$ stays fixed while the spring is loaded.                                                                                                                                       |
| `contact.damping_ratio`              | `0.0`            | Approach-damping parameter $`\zeta\in[0,1]`$. The coefficient is $`c_n=\tau_n K_n`$, with $`\tau_n=2\zeta\ell_s/c_s`$ taken from the reference surface layer of the constrained node and the P-wave speed of its body. It is not, in general, the modal damping ratio of a pair ([law](theory.md#approach-damping)). |
| `contact.friction.mu`                | `0.3`            | Coulomb coefficient $`\mu_f`$, nonnegative and finite. Taylor mode forces it to 0.05.                                                                                                                                                                                                                                |
| `contact.friction.penalty_factor`    | `0.5`            | Tangential spring ratio $`K_t/K_n\in(0,1]`$. Zero friction gives zero tangential force.                                                                                                                                                                                                                              |
| `contact.friction.use_spring_only`   | `true`           | Limit friction to $`\mu_f f_n`$ using only the normal spring. `false` adds the damper force to the normal force and is invalid with both friction and damping positive. Without damping both limits coincide.                                                                                                        |
| `contact.retention_transits`         | `3.0`            | Nonnegative $`N_r`$ sets retention time $`T_r=N_r h_{\mathrm{contact}}/c_{\max}`$, with $`c_{\max}`$ equal to `c_wave`. A two-step jitter allowance remains even at zero.                                                                                                                                            |
| `contact.search.surf_all`            | `true`           | `true` selects the full initial target exterior, required for assemblies. `false` selects faces at reference z=0 within mesh tolerance. These faces supply masters for `bullet_slave` and slave nodes for `plate_slave`.                                                                                             |
| `contact.search.dip_factor_fwd`      | `2.0`            | Nonnegative factor of the forward search envelope. It does not change the [face-selection rule](#search-extent-and-cost).                                                                                                                                                                                            |
| `contact.search.rev_topk`            | `8`              | Centroid seed count for reverse search. Bounds complete the candidate set regardless of the count. `<=0` searches every active valid face.                                                                                                                                                                           |
| `contact.search.quad_degeneracy_eps` | `1e-6`           | Positive relative face-area threshold $`\varepsilon`$. It affects eligibility and routes near-degenerate quads to the per-pair fallback projection before the validity checks below.                                                                                                                                 |

**Face validity.** With longest face edge $`\ell`$, a quad is valid when
there is a unit direction along which the projections of all four
bilinear-map corner normals exceed $`\varepsilon\ell^2`$. Those normals use
the reference coordinates $`[-1,1]^2`$, so each is one quarter of the cross
product of its adjacent edges. A triangle requires
$`2A\gt 4\varepsilon\ell^2`$, where $`A`$ is its area. The checks include
rounding reserves. A valid face does not guarantee that the closest-point
search converges
([search limits](theory.md#search-and-exposed-boundary-continuation)).

**Retention.** Separation can close and clear a spring before retention
expires. Reopening within that period adds no new onset sample. A change of
facet preserves a loaded spring, which still requires resolved geometry.
Removal can transfer or close the spring through the
[removal work account](theory.md#damage-and-material-removal).

#### Search extent and cost

`plate_slave` always searches nodes with contact history. For other target
nodes, it first screens by distance from the projectile.

- Under MPI, each worker's projectile-face box is expanded by
  $`\sqrt2\,h_\mathrm{contact}`$ per coordinate, plus a rounding-error bound.
- In serial, the box of the active faces is expanded by
  $`2h_\mathrm{contact}`$.

New contact requires depth $`\le h_\mathrm{contact}`$ and tangential offset
$`\le`$ depth, hence distance $`\le\sqrt2\,h_\mathrm{contact}`$. The screen
retains eligible nodes at the evaluated configuration.

Selection minimizes computed distance. The previous face wins exact ties
only. A nearer excluded face can still [block a loaded pair](output.md#conditions-that-stop-a-run)
despite a farther valid face. Ordinary projections can use the best point
found without a [closest-point guarantee](theory.md#search-and-exposed-boundary-continuation).

#### Choose the penalty multiplier

`kn_beta` scales a stiffness derived from the mesh and material. A fixed
multiplier can give different overlap after either changes.

1. State the penetration or response requirement that the case must meet.
2. Compare increasing multipliers with every other control fixed.
3. For each one, inspect the raw penetration relative to `h_contact`, the
   first-contact onset depth, the impulse, the response histories, the spring
   storage and the step count
   ([contact measurements](output.md#contact-measurements-and-thresholds)).
4. Assess the sensitivity to the step size and to the mesh separately.

A stiffer penalty can shorten the stable step. Damping changes the contact
law. Reporting thresholds leave $`K_n`$ and the law unchanged and impose
no penetration limit.

### `erosion`

Damage can delete failed cells. Collapse, geometric and fold rules can
also delete unfailed cells. `run_status.json` counts numerical removal
separately under `removal`. See
[`NUMERICAL_REMOVAL_CONFIGURED`](output.md#model-scope) in `model_scope`.

| Parameter                                     | Default    | Meaning                                                                                                                                                                                                                                                                                                                      |
| --------------------------------------------- | ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `erosion.element_deletion.enable`             | `true`     | Delete cells from constitutive damage at the accepted state. Requires `model.damage.enable` ([damage and removal](theory.md#damage-and-material-removal)).                                                                                                                                                                   |
| `erosion.element_deletion.min_failed_points`  | `1`        | Delete a cell after this many failed material points. Use `"all"` or a positive integer no greater than the point count of each eligible cell.                                                                                                                                                                               |
| `erosion.collapse_deletion.enable`            | `true`     | After the [whole-cell check](output.md#conditions-that-stop-a-run), select cells with a material point violating `j_gp_abort` or `sigma_gp_abort` and delete them on step acceptance. With deletion off, collapse stops the run.                                                                                             |
| `erosion.collapse_deletion.bodies`            | `"both"`   | Apply collapse deletion to `both`, `plate` or `bullet`. A collapsed GP in an unselected body stops the run.                                                                                                                                                                                                                  |
| `erosion.geometric.enable`                    | `true`     | Before the material update, select cells with any point confirmed below `erosion.geometric.j_min`, independently of DC. An undecided cell must pass the whole-cell check to remain. Nonfinite or unresolved selected material stops the run. See [body requirements](configuration_index.md#removal-and-distortion-control). |
| `erosion.geometric.bodies`                    | `"plate"`  | Apply the threshold to `plate`, `bullet` or `both`. Including `bullet` disables the [projectile-fold rule](#projectile-fold-rule).                                                                                                                                                                                           |
| `erosion.geometric.j_min`                     | `0.05`     | Removal threshold on the pointwise `det(J_current)/det(J_reference)`, strictly between zero and one. With geometric removal enabled it must exceed `limits.abort.cell_jacobian_min`.                                                                                                                                         |
| `erosion.geometric.erode_folded_bullet_cells` | `null`     | `null` applies the [projectile-fold rule](#projectile-fold-rule) where its conditions hold. An explicit value must agree with those conditions.                                                                                                                                                                              |
| `erosion.orphan_node_treatment`               | `"retain"` | `retain` preserves the last positive numerical inertia of deleted elements and lets orphan nodes coast. At nodes with zero surviving physical mass, `freeze` records removed kinetic energy and momentum, then zeros mass, inverse mass and velocity.                                                                        |

#### Projectile-fold rule

A fold occurs when a cell's local volume ratio becomes nonpositive.
The automatic rule applies only when all three conditions hold.

- `erosion.geometric.enable=true` and `erosion.geometric.bodies="plate"`.
- The projectile is deformable and the case is outside Taylor mode.
- DC is off or `distortion.dc_bodies="both"`.

Leave `erode_folded_bullet_cells=null` to follow these conditions. An explicit
`true` is valid only inside this scope, `false` only outside it.

If a projectile cell fails the whole-cell check under this rule, only an
exactly confirmed fold triggers fold removal. The target's
`erosion.geometric.j_min` does not apply. **Unconfirmed and undecided cells
are retained without passing** and reported in
[`stability_reasons`](output.md#assessments-at-completion). Collapse checks
and other configured removal rules still apply.

Outside this exception every retained cell must pass the whole-cell check.
Selecting `erosion.geometric.bodies="bullet"` or `"both"` with geometric
removal enabled and `erode_folded_bullet_cells=null` applies the threshold
to projectile cells.

`run_setup.json` records the input and resolved rule. In `run_status.json`,
[`whole_cell_check`](output.md#projectile-fold-check-counts) counts cell
evaluations. Read `failed_evaluations`, `folds_not_confirmed` and
`not_passed_retained` together. Undecided checks skip the exact test and
increase `not_passed_retained`, so zero `folds_not_confirmed` alone cannot
establish validity.

### `limits`

`floors` keep arithmetic defined. `abort` limits stop the run or select
cells for removal. `report` thresholds only affect assessment. See the
[ordering constraints](#cross-parameter-checks).

| Parameter                                 | Default | Meaning                                                                                                                                                                                                                                                                                                                                                          |
| ----------------------------------------- | ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `limits.floors.j_min`                     | `1e-06` | Dimensionless floor for constitutive volume weights, mean-volume calculations and local deformation admissibility in the multiplicative update.                                                                                                                                                                                                                  |
| `limits.floors.j_inv_min`                 | `0.01`  | Dimensionless floor on `abs(det(F))` in the regularized inverse for viscosity rates and their step bounds only. Collapse and whole-cell checks still apply.                                                                                                                                                                                                      |
| `limits.floors.j_comp_min`                | `0.3`   | Volumetric continuation threshold $`J_c`$. Below $`J_c`$ the hyperelastic model continues its potential, while the hypoelastic model bounds the mean stress from below by $`K\log(J_c)/J_c`$. With thermal expansion both use $`\bar J/\bar H`$, and the hypoelastic model stops at that stress limit ([pressure laws](theory.md#strength-return-and-pressure)). |
| `limits.abort.j_gp_abort`                 | `0.05`  | Gauss-point limit on `det(F)`. Crossing it selects the cell for enabled collapse deletion or stops the run.                                                                                                                                                                                                                                                      |
| `limits.abort.sigma_gp_abort`             | `0.02`  | Limit on the minimum singular value at a Gauss point, handled like `j_gp_abort`.                                                                                                                                                                                                                                                                                 |
| `limits.abort.j_abort_min`                | `1e-10` | Dimensionless limit in (0,1] on the [quadrature-based element mean](theory.md#element-geometry-measures), separate from point and whole-cell minima. Failure stops the CLI or restores the accepted state in a restoring API call.                                                                                                                               |
| `limits.abort.cell_jacobian_min`          | `1e-08` | Minimum pointwise ratio det(J_current)/det(J_reference) that the whole-cell check requires at the end of the trial, in (0,1]. The sign of the reference map is guaranteed at startup.                                                                                                                                                                            |
| `limits.abort.cell_jacobian_max_depth`    | `6`     | Integer subdivision limit in [0,8]. Cells pass, violate the limit or remain undecided. Retained cells must pass except under the [projectile-fold rule](#projectile-fold-rule). Nonfinite or unclassifiable geometry stops the run.                                                                                                                              |
| `limits.report.validity_j_min`            | `0.85`  | Advisory Gauss-point `det(F)` threshold. Choose it from the compression range where the card's constant bulk modulus applies. Crossings appear in `run_status.json` under `model_validity` without stopping the run.                                                                                                                                             |
| `limits.report.validity_sigma_min`        | `0.5`   | Advisory observation level for the minimum stretch, reported like `validity_j_min` ([model validity](output.md#model-validity-boundary)).                                                                                                                                                                                                                        |
| `limits.report.energy_closure_tol`        | `0.015` | Fraction in (0,1] of positive initial kinetic energy. `energy` in `run_status.json` flags sampled `accounted_energy_with_contact_storage` drift and maximum closed-endpoint work residual separately. Also scales rigid-projection dissipation assessment. Zero or nonfinite reference energy or incomplete endpoint coverage prevents a pass.                   |
| `limits.report.pen_target_fraction`       | `0.1`   | Fresh onset depth as a fraction of `h_contact` in (0,1). Controls `CONTACT_ONSET_DEPTH_EXCEEDED` and warning counts. The separate run-wide `CONTACT_PENETRATION_TARGET_EXCEEDED` threshold is 1.0h. Neither sets stiffness.                                                                                                                                      |
| `limits.report.stability_cfl_max`         | `0.9`   | **Reference only.** Assessment threshold in (0,1] for `time.cfl_safety`. Exceeding it adds `TIME_STEP_STABILITY_LIMIT_EXCEEDED` (status `COMPLETED_CHECKS_NOT_PASSED`). The stability limit remains one and step selection stays unchanged.                                                                                                                      |
| `limits.report.stability_contact_cfl_max` | `0.5`   | **Reference only.** Reporting threshold in (0,1] for the [measured contact ratio](#how-the-step-is-selected). Exceeding it adds `CONTACT_STEP_RESOLUTION_FLAG_EXCEEDED` without changing the critical step, step selection or completion status.                                                                                                                 |

The terminal [momentum balance](output.md#momentum-balance) uses numerical
lumped inertia and a computed round-off allowance for accepted half-step
impulses. It has no configurable threshold. Without an accepted state,
`run_status.json` marks the balance unmeasured under `momentum`.

### `distortion`

[Distortion control](theory.md#distortion-control) (DC) corrects velocities
or adds forces to resist cell collapse.

| Parameter                        | Default               | Meaning                                                                                                                                                                                                                                                                                                                                                                                                    |
| -------------------------------- | --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `distortion.dc_mode`             | `"off"`               | `off`, `impulse` (mass-metric velocity projection) or `force` (GP barrier). Strings `"1"` and `"0"` mean `force` and `off`. Both require `dc_cell=false` and corner force off.                                                                                                                                                                                                                             |
| `distortion.dc_bodies`           | `"both"`              | Apply DC to `both`, `plate` or `bullet`. Covers GP, corner and whole-cell rows and force and corner-force terms for all instances of a class. Excludes rigid projectiles.                                                                                                                                                                                                                                  |
| `distortion.dc_cell`             | `false`               | In `impulse` mode, add adaptive constraints to correct whole-cell geometry without enabling damage or deletion. The run stops if no admissible correction is found in `solvers.dc.cell_max_passes` passes. `distortion_control_work` records signed work. `DC_IMPULSE_KE_INJECTION` flags kinetic-energy gain from non-restoring applications or cumulative gain exceeding 10⁻⁶ of initial kinetic energy. |
| `distortion.dc_r`                | `0.1`                 | Force-barrier asymptote and impulse stretch threshold. Require `0 <= dc_r < dc_r_act`. Rows already below the threshold arrest further compression without restoring stretch. Corner force needs `dc_r>0` and uses `dc_r` times the minimum distance between distinct reference vertices for activation distance and span.                                                                                 |
| `distortion.dc_r_act`            | `0.2`                 | GP barrier activation and initial impulse screen, with `dc_r < dc_r_act <= 1`. The barrier acts only below this stretch. The [whole-cell check](output.md#conditions-that-stop-a-run) can reject the drift before activation.                                                                                                                                                                              |
| `distortion.dc_d_floor`          | `0.005`               | Dimensionless barrier distance floor in `(0, dc_r_act - dc_r)`.                                                                                                                                                                                                                                                                                                                                            |
| `distortion.impulse.corner`      | `true`                | Include corner stretch rows in impulse mode. It selects no corner-force and no force-barrier terms.                                                                                                                                                                                                                                                                                                        |
| `distortion.corner_force.enable` | `false`               | Corner-force supplement to the impulse correction. Requires `dc_mode="impulse"` and `distortion.dc_r>0`.                                                                                                                                                                                                                                                                                                   |
| `distortion.corner_force.beta`   | `0.08506944444444464` | Positive dimensionless corner-force multiplier setting [stiffness](theory.md#distortion-control) $`K_e`$ (N/m). The default β=1/0.96²−1 represents a nominal 4% frozen-step reduction. Require finite 4β.                                                                                                                                                                                                  |

The [execution switches](#changing-safeguards-deliberately) below preserve
the impulse solve's acceptance checks.

| Parameter                                             | Default | Meaning                                                                                                                                                                                                         |
| ----------------------------------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `distortion.impulse.speed.fast_rows`                  | `false` | With `dc_cell` and `impulse.corner` on, reuse SVD factors of unchanged corner maps within one native impulse application. Under MPI, also fuse rank reductions for every impulse application.                   |
| `distortion.impulse.speed.scan_prefilter`             | `false` | With `dc_cell` and `impulse.corner` on, skip corner SVD in whole-cell rebuild scans only where the start-of-step screen and SVD rounding bound rule out a constraint. Uncertain corners receive the full check. |
| `distortion.impulse.speed.colour_deferred_completion` | `false` | Under MPI, combine each colour's completion agreement with the next update agreement. Saves one collective per colour except the last, preserving accepted values.                                              |
| `distortion.impulse.speed.coarse_persistent_worker`   | `false` | Reuse one native worker per process for coarse impulse proposals. All proposals still undergo validation. After worker failure, later requests use one-shot workers.                                            |

### `regularization`

| Parameter                                     | Default | Meaning                                                                                                                                                                                                                                                                                              |
| --------------------------------------------- | ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `regularization.bulk_visc.enable`             | `true`  | Linear and quadratic volumetric artificial viscosity ([bulk viscosity](theory.md#bulk-viscosity)).                                                                                                                                                                                                   |
| `regularization.bulk_visc.b1`                 | `0.06`  | Nonnegative linear bulk-viscosity coefficient, active in compression and expansion.                                                                                                                                                                                                                  |
| `regularization.bulk_visc.b2`                 | `1.2`   | Nonnegative coefficient whose square multiplies the quadratic term, which acts in compression only.                                                                                                                                                                                                  |
| `regularization.strain_rate_viscosity.enable` | `false` | [Mesh-scaled damping](theory.md#strain-rate-viscosity) of compression and deviatoric flow including uniform shear. Requires bulk viscosity off and `model.irs_order=1` or `2`. `strain_rate_viscosity_work_share` reports cumulative dissipation as a share of `numerical_work`.                     |
| `regularization.strain_rate_viscosity.c1`     | `0.3`   | Nonnegative dimensionless compression coefficient for strain-rate viscosity only.                                                                                                                                                                                                                    |
| `regularization.strain_rate_viscosity.c2`     | `0.8`   | Nonnegative dimensionless deviatoric coefficient for strain-rate viscosity only.                                                                                                                                                                                                                     |
| `regularization.hourglass_control`            | `"off"` | [Stabilization](theory.md#hourglass-stabilization) for one-point HEX8 and WEDGE6. `viscous`, `physical` and `material` require `model.irs_order=0`. Wedges use viscous stabilization for all three. [Mesh validation](output.md#conditions-that-stop-a-run) rejects `off` for these one-point cells. |

Material hourglass requires `hypo`, `gn`, thermal coupling off and
`erosion.element_deletion.min_failed_points` of `"all"` or `1`.

### `output`

See the [output guide](output.md) for file contents and sampling times.

| Parameter                                                                | Default                    | Meaning                                                                                                                                                                                                                                                                                            |
| ------------------------------------------------------------------------ | -------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `output.console`                                                         | `"standard"`               | `standard` selects the [13-column monitor](output.md#impact_monitortxt). `full` expands it, prints detailed output and final status JSON, and writes `effective_config.json` and `energy_channels.txt`. Both keep `run_setup.json`, `history.jsonl` and the same numerical checks.                 |
| `output.archive_sources`                                                 | `true`                     | Save package sources, data and notices in the [run directory](output.md#run-files). `false` skips this archive only.                                                                                                                                                                               |
| `output.mon_every`                                                       | `50`                       | Positive number of accepted steps between monitor rows. Validity and closed-work checks run independently.                                                                                                                                                                                         |
| `output.vtk.enable`                                                      | `true`                     | Write the temporal `impact.vtkhdf` visualization file. `false` skips visualization sampling and projection.                                                                                                                                                                                        |
| `output.vtk.asynchronous`                                                | `false`                    | Rank 0 writes each VTKHDF step on its I/O thread. Sampling and MPI stay on the main thread, and the next frame or the final drain waits for the queued step.                                                                                                                                       |
| `output.vtk.gzip`                                                        | `4`                        | Deflate level per field and step, 0..9 (0 = uncompressed). The values stay exact.                                                                                                                                                                                                                  |
| `output.probe.x0`, `output.probe.y0`, `output.probe.r`, `output.probe.z` | `0`, `0`, `0.005`, `0.001` | Absolute plate probe centre, positive radius and depth in metres. The point probe sits at z=0. PEEQ uses the cylinder `0<z<output.probe.z`. Keep the cylinder strictly inside the plate in x,y and `0<output.probe.z<=geometry.plate.thickness`. The probe stays fixed as impact position changes. |
| `output.plastic_cells`                                                   | `false`                    | Write `plastic_cells_rank<R>.npz` at termination. For each local cell it holds the committed plastic work, the activity, the body class, the Gmsh material-region tag and the reference vertices. The material-hourglass `material_hg_work_corr` work is reported separately.                      |

### `execution`

| Parameter                     | Default    | Meaning                                                                                                                                                                                                                                                                                                                      |
| ----------------------------- | ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `execution.use_cpp`           | `false`    | `false` selects serial Python kernels. `true` selects all three native bundles. Omitted or `null` selects native under MPI, which rejects `false`. Missing modules cause input rejection. A stale build [stops solver setup](output.md#run-status).                                                                          |
| `execution.threads`           | `4`        | Positive serial OpenMP thread count. Even Python kernels require this many allowed CPUs at startup. MPI forces one per rank before checking affinity.                                                                                                                                                                        |
| `execution.omp_wait_policy`   | `"auto"`   | `auto` gives passive waiting under MPI and inherits the runtime policy in serial. Other choices are `active`, `passive` and `inherit`. `OMP_WAIT_POLICY` overrides the field. `run_setup.json` records that override as `active` or `passive` and preserves `auto` when selected. Explicit `GOMP_SPINCOUNT` stays unchanged. |
| `execution.gc.mode`           | `"freeze"` | `freeze` runs garbage collection after setup, freezes surviving tracked objects and unfreezes them after stepping. `none` keeps Python defaults. `freeze_periodic` unfreezes, collects and refreezes every `refreeze_steps` accepted steps. Ranks agree on failures before continuing.                                       |
| `execution.gc.refreeze_steps` | `null`     | Positive integer interval for `freeze_periodic`, otherwise `null`. Choose it using available memory and measured peak memory per rank in short runs.                                                                                                                                                                         |

### `parallel`

See [MPI execution](running.md#mpi-execution) for launch and binding.

| Parameter                                  | Default     | Meaning                                                                                                                                                                                                                                      |
| ------------------------------------------ | ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `parallel.use_mpi`                         | `false`     | Distributed mesh, fields and contact. Requires mpi4py, three native modules and at least three ranks (one empty coordinator and at least two workers). Explicit `execution.use_cpp=false` or `IMPY_USE_CPP=0` fails validation.              |
| `parallel.contact.query_batch`             | `1024`      | Positive maximum number of slave points in one peer-search message. It controls transport memory and latency only.                                                                                                                           |
| `parallel.contact.max_concurrent_messages` | `8`         | Positive size of the peer-search window. A smaller window limits the concurrent peer packets and the transient memory, but requires more exchange phases.                                                                                    |
| `parallel.contact.balance_interval`        | `1`         | Interval between load-balancing checks in completed contact calls. Zero keeps fixed owners. Migration changes work distribution and summation grouping.                                                                                      |
| `parallel.contact.reply_threads`           | `1`         | Positive size of each rank's native [contact reply team](#reply-teams-and-core-lending) under MPI. Inactive in serial.                                                                                                                       |
| `parallel.lending.contact`                 | `"off"`     | `lend` lets waiting MPI ranks lend their logical CPUs to another rank's reply team. Inactive in serial. See [requirements](#reply-teams-and-core-lending).                                                                                   |
| `parallel.lending.constitutive`            | `"off"`     | `lend` lets eligible fused hypoelastic updates borrow waiting ranks' CPUs. Other calls keep serial kernels. Requires MPI and `parallel.lending.contact="lend"`.                                                                              |
| `parallel.lending.min_request_bytes`       | `0`         | Lend in a contact window when any rank receives at least this many request bytes. Zero means unset. Lending requires a positive value. Compare [loop costs](#execution-and-cost) as lower thresholds admit more windows.                     |
| `parallel.partition.method`                | `"dolfinx"` | `dolfinx` uses the default graph partitioner. `gp` requires MPI and estimates work from material-point counts. For one-point integration it uses standard quadrature counts for costing only.                                                |
| `parallel.partition.gp.edges`              | `"unit"`    | Dual graph edge weights. `shared_vertices` approximates interface cost and requires `gp`. Otherwise use `unit`.                                                                                                                              |
| `parallel.partition.gp.focus_radius`       | `0.0`       | Nonnegative radius in metres around each impact centre. Applies `focus_weight` to target cells inside. Zero disables it.                                                                                                                     |
| `parallel.partition.gp.focus_weight`       | `1.0`       | GP partition cost factor, at least one, for the plate cells inside the focus radius. A value above one requires GP partitioning and a positive focus radius.                                                                                 |
| `parallel.partition.gp.bullet_weight`      | `1.0`       | GP partition cost factor, at least one, for projectile cells. A value above one requires GP partitioning.                                                                                                                                    |
| `parallel.partition.gp.bullet_front`       | `0.0`       | Nonnegative distance in metres behind the tip along the impact axis. Zero weights the entire projectile. A positive distance restricts weighting and needs `bullet_weight>1`.                                                                |
| `parallel.partition.gp.classes`            | `""`        | Distinct comma-separated `projectile`, `contact_faces` or `impact_zone` (target cells within `focus_radius` of an impact centre). Requires `gp` and both weights equal to one. Empty uses one work constraint. Imbalance limits are targets. |

IMPPY drops sparse or unavailable classes and prints
`[partition gp] class <name> is not balanced: <reason>`. For example,
`impact_zone` is dropped when `parallel.partition.gp.focus_radius is zero`.

#### Reply teams and core lending

Ordinary reply teams have no fixed size limit. Each rank's complete team must
fit its allowed CPUs concurrently with all other teams on the node.
Benchmark short runs with identical physical inputs. Extra synchronization
can slow small contact patches. Constitutive lending also depends on local
material-point workload.

**[Core lending](running.md#core-lending)** lets waiting ranks share their
CPUs. Set `parallel.lending.contact="lend"` and check these requirements.

- Set `parallel.contact.reply_threads` to 2–256 and
  `parallel.lending.min_request_bytes` to a positive integer.
- Use Linux. Bind each rank to one distinct logical CPU (hardware thread).
  Use at most 256 ranks per node. Unset `IMPY_CONTACT_REPLY_POOL`.
- Use passive waiting. Under MPI, `execution.omp_wait_policy="auto"` gives
  passive waiting unless `OMP_WAIT_POLICY` overrides it. Resolved `active`
  or `inherit` fails. Leave `GOMP_SPINCOUNT` unset, blank or `0`.

Rank 0 prints the team on a `[contact-lend]` line at startup.

**Optional idle-core pool.** Without lending, `IMPY_CONTACT_REPLY_POOL`
can list comma-separated spare CPU IDs. Use the same pool on every
node-local rank, within every rank's affinity mask. Allow at least
`node_local_ranks × (parallel.contact.reply_threads − 1)` pool CPUs and
one distinct CPU per rank outside it. A single-CPU mask cannot fit a pool.
Rank 0 prints `[contact-reply]` at startup. The capacity check neither pins
threads nor reserves CPUs from other applications.

### `solvers`

DC controls distortion. KIN solves velocity-level contact for a rigid body.

| Parameter                    | Default | Meaning                                                                                                                                                                                                               |
| ---------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `solvers.rtol`               | `1e-10` | Positive dimensionless relative KKT tolerance, shared by the DC and KIN solves.                                                                                                                                       |
| `solvers.fe_factor`          | `8.0`   | Forward-error safety factor on the machine-epsilon estimate, in [1, inf).                                                                                                                                             |
| `solvers.dc.max_sweeps`      | `100`   | Integer projected sweep limit per fixed constraint set in [1,10000]. Final solve failure [rejects the step](concepts.md#glossary). A limit of 1 skips cold restart, coarse recovery and the stalled whole-cell patch. |
| `solvers.dc.relaxation`      | `1.0`   | Projected SOR factor in (0,2). One gives the standard update. If a nonunit factor has not converged halfway through the sweep limit, the solve restarts with one at the same tolerances.                              |
| `solvers.dc.stretch_atol`    | `1e-12` | Positive absolute bound of DC on a singular-stretch increment.                                                                                                                                                        |
| `solvers.dc.jacobian_atol`   | `1e-12` | Positive absolute bound of whole-cell DC on a determinant-ratio increment.                                                                                                                                            |
| `solvers.dc.cell_max_passes` | `16`    | Maximum number of adaptive whole-cell solve passes, an integer in [1,100]. Exhausting it rejects the step, as for `solvers.dc.max_sweeps`.                                                                            |
| `solvers.kin.max_sweeps`     | `100`   | Integer rigid-contact iteration limit in [1,10000]. Exhaustion rejects the step. The KKT checks stay fixed.                                                                                                           |
| `solvers.kin.gap_rel`        | `1e-09` | Positive dimensionless coefficient. Multiplied by the handover depth [m], it gives the KIN gap tolerance.                                                                                                             |
| `solvers.kin.i_cond_rel`     | `1e-12` | Positive dimensionless bound on the inertia conditioning, relative to its scale.                                                                                                                                      |

With `distortion.dc_cell=true`, DC checks the endpoint after solving its
linear rows. An unresolved endpoint can add rows and require another pass.
Coarse proposals and reduced-space recovery still need to pass feasibility,
stationarity and complementarity checks. Iteration limits leave those tests
and the geometric threshold unchanged.

### `debug`

Diagnostics add work or storage without changing the selected laws.

| Parameter                    | Default | Meaning                                                                                                                                                                                                                                                                                     |
| ---------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `debug.store_strain_tensors` | `false` | Allocate [strain diagnostics](#strain-diagnostics) accessible only via `ExplicitSolver.material.history.e` and `.ep`. Force, hardening and step calculations ignore them.                                                                                                                   |
| `debug.contact_diagnostics`  | `false` | **Reference only.** Add contact-work truncation, closure and orphan-node columns to the full monitor, `contact_diagnostics` to each `history.jsonl` row and [per-rank events](output.md#run-files) to `contact_record_rank<R>.npz`.                                                         |
| `debug.timestep_terms`       | `false` | **Reference only.** Write the [selection inputs and accepted-step annotations](output.md#per-step-timestep-trace) of each accepted step to `timestep_terms.jsonl`. The file can be large.                                                                                                   |
| `debug.event_timers`         | `0`     | **Reference only.** Timing slots per rank, zero to disable. Ranks agree on allocation failures before output setup. Excess events count as dropped. Writes `event_timers_rank<RRR>.npz` after stepping. Scopes may overlap without added barriers.                                          |
| `debug.capture`              | `[]`    | **Reference only.** Serial contact capture requests ([Contact capture files](#contact-capture-files)).                                                                                                                                                                                      |
| `debug.fric_debug`           | `false` | **Reference only.** Print periodic `FRICDBG` summaries of tangential work and slip to stdout during contact. Excluded from the energy balance. Zero friction yields no sliding-work data.                                                                                                   |
| `debug.kink_diagnostic`      | `false` | **Reference only.** Accumulate elastic/plastic energy mismatch for flowing hypo/GN and multiplicative updates in `diagnostics.kink` of every `history.jsonl` row. Zero unless enabled. Excluded from mechanical work.                                                                       |
| `debug.dc_debug`             | `false` | **Reference only.** Write `# DCDBG` work and row diagnostics to the monitor stream when an impulse distortion correction executes.                                                                                                                                                          |
| `debug.pd_probe`             | `false` | **Reference only.** Print `PDPROBE` summaries of plastic increment and yield overshoot to stdout for flowing hypoelastic points. This adds diagnostic work and can bypass the fused hypo update.                                                                                            |
| `debug.opposite_overlap`     | `false` | **Reference only.** Search the opposite contact direction in serial. This adds no forces or second owning pass. The CLI saves no counts.                                                                                                                                                    |
| `debug.residue_dump_step`    | `-1`    | **Reference only.** Serial contact evaluation index to dump, or `-1` to disable. Indices count evaluations independently of monitor frames. Writes largest per-pair work residues and counts to `residue_dump_step<N>.txt` in the working directory. Repeated evaluations may overwrite it. |
| `debug.contact_event_trace`  | `false` | **Reference only.** Add the accepted contact-energy event boundaries as monitor comments. VTK frames are unaffected.                                                                                                                                                                        |

#### Strain diagnostics

With `debug.store_strain_tensors=true`, both tensors have six dimensionless
spatial components, ordered `(xx, yy, zz, xy, yz, xz)`, with tensorial shear.

`history.e` is the deviatoric stress estimate $`s/(2\mu)`$ for `hypo`, or the
deviatoric elastic log stretch for `hyper`. It excludes volume strain.
`history.ep` accumulates plastic flow transported by the total-polar
increment according to

```math
E^p_{n+1}=Q E^p_n Q^T+\Delta\varepsilon_p,\qquad Q=R_{n+1}R_n^T.
```

This diagnostic is neither $`\log F_p`$ nor a tensor whose norm gives the
accumulated PEEQ. Deleted or removal-selected points keep their tensor and
frame. Storing these fields adds work and bypasses the fused hypoelastic
update.

#### Contact capture files

For serial contact diagnostics, request unique integer `[step, node]` pairs
with `step>=1` and `node>=0`. Use the zero-based IMPPY physical vertex index
(serial mesh row). Gmsh node tags use a different numbering scheme.

```json
{ "debug": { "contact_diagnostics": true, "capture": [[12, 34]] } }
```

This captures node 34 at evaluations 11 and 12 (`step-1` and `step`),
including consumed terminal or repeated evaluations. A dump does not
confirm step acceptance. A missing dump can mean the run never reached
the request.

Find the dumps and frozen inputs beside `contact_record_rank0.npz`,
named by step and consumption ordinal. Read numeric arrays with
`allow_pickle=False`. Restore frozen snapshots only from trusted sources
because Python pickle can execute code.

## Overrides and checks

### Environment overrides

For a single launch, set an environment variable such as `IMPY_TEND`
(seconds). Resolution proceeds from lowest to highest priority.

1. Library defaults and [presets](#defaults-presets-and-null) fill unspecified fields.
2. The standard and advanced files supply explicit settings.
3. The variables below override the input pair.
4. Taylor mode forces a flat nose and friction 0.05, overriding even
   `IMPY_MU_FRIC`. MPI forces one computational thread per rank.

Use the variable names as shown. Boolean switches accept only `0` or `1`.
Numeric overrides must pass the same checks as JSON. To request `null`,
unset the variable and put `null` in the input. Verify the resolved
[internal values](configuration_index.md#input-names-and-the-library-api)
under `config` in `run_setup.json`.

| Environment variable                   | Configuration field                           | Value                                                                                                     |
| -------------------------------------- | --------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `IMPY_IRS_ORDER`                       | `model.irs_order`                             | integer                                                                                                   |
| `IMPY_VOL_MODEL`                       | `model.constitutive_model`                    | `hypo` / `hyper`                                                                                          |
| `IMPY_STRESS_RATE`                     | `model.stress_rate`                           | `gn` / `jaumann`                                                                                          |
| `IMPY_CFL_SAFETY`                      | `time.cfl_safety`                             | number in (0,1)                                                                                           |
| `IMPY_CONTACT_CFL`                     | `time.contact_cfl`                            | number in (0,1]                                                                                           |
| `IMPY_STEP_GROWTH`                     | `time.step_growth`                            | 0 / 1                                                                                                     |
| `IMPY_TEND`                            | `time.t_end`                                  | seconds                                                                                                   |
| `IMPY_ENERGY_TOL`                      | `limits.report.energy_closure_tol`            | fraction                                                                                                  |
| `IMPY_DT_COMPOSITE`                    | `time.dt_composite.enable`                    | 0 / 1                                                                                                     |
| `IMPY_DT_WORK_RESIDUAL_LIMIT`          | `time.dt_composite.work_residual_limit`       | joules                                                                                                    |
| `IMPY_RIGID_BULLET`                    | `scenario.rigid_bullet.enable`                | 0 / 1                                                                                                     |
| `IMPY_BULLET_MASS`                     | `scenario.rigid_bullet.mass_override`         | kilograms                                                                                                 |
| `IMPY_BULLET_DENSITY_SCALE`            | `materials.bullet_density_scale`              | positive number                                                                                           |
| `IMPY_V_BULLET`                        | `scenario.v_bullet`                           | m/s                                                                                                       |
| `IMPY_MU_FRIC`                         | `contact.friction.mu`                         | nonnegative number                                                                                        |
| `IMPY_TAYLOR`                          | `benchmark.case`                              | 0 / 1 (1 selects `taylor`)                                                                                |
| `IMPY_PLATE_T`                         | `geometry.plate.thickness`                    | metres                                                                                                    |
| `IMPY_BULLET_GEOM`                     | `geometry.bullet.preset`                      | `legacy` / `b32core`                                                                                      |
| `IMPY_BULLET_R`                        | `geometry.bullet.radius`                      | metres                                                                                                    |
| `IMPY_NOSE_LEN`                        | `geometry.bullet.nose_length`                 | metres                                                                                                    |
| `IMPY_TIP_R`                           | `geometry.bullet.tip_radius`                  | metres                                                                                                    |
| `IMPY_BULLET_LCYL`                     | `geometry.bullet.length`                      | metres                                                                                                    |
| `IMPY_TILT_DEG`                        | `geometry.impact.tilt_deg`                    | degrees                                                                                                   |
| `IMPY_NZ_PLATE`                        | `mesh.plate.nz`                               | integer                                                                                                   |
| `IMPY_NTHETA_BULLET`                   | `mesh.bullet.ntheta`                          | integer                                                                                                   |
| `IMPY_PLATE_MAT`                       | `materials.plate`                             | card name in `plates`                                                                                     |
| `IMPY_BULLET_MAT`                      | `materials.bullet`                            | card name in `bullets`                                                                                    |
| `IMPY_THERMAL`                         | `model.thermal.enable`                        | 0 / 1                                                                                                     |
| `IMPY_THERMAL_DILATATION`              | `model.thermal.dilatation`                    | 0 / 1                                                                                                     |
| `IMPY_THERMAL_BETA`                    | `model.thermal.beta`                          | fraction                                                                                                  |
| `IMPY_CONTACT_DAMPING_RATIO`           | `contact.damping_ratio`                       | number                                                                                                    |
| `IMPY_CONTACT_ROLE`                    | `contact.role`                                | `bullet_slave` / `plate_slave` / `auto`                                                                   |
| `IMPY_KIN_CONTACT`                     | `scenario.rigid_bullet.kin_contact`           | 0 / 1                                                                                                     |
| `IMPY_SURF_ALL`                        | `contact.search.surf_all`                     | 0 / 1                                                                                                     |
| `IMPY_KN_BETA`                         | `contact.kn_beta`                             | positive number                                                                                           |
| `IMPY_DC`                              | `distortion.dc_mode`                          | `impulse` / `force` / `off`. Aliases `1` → `force`, `0` → `off`. Both require `distortion.dc_cell=false`. |
| `IMPY_ERODE_FOLDED_BULLET`             | `erosion.geometric.erode_folded_bullet_cells` | 0 / 1                                                                                                     |
| `IMPY_DELETE_COLLAPSED_ELEMENTS`       | `erosion.collapse_deletion.enable`            | 0 / 1                                                                                                     |
| `IMPY_DC_CORNER`                       | `distortion.impulse.corner`                   | 0 / 1                                                                                                     |
| `IMPY_CORNER_FORCE`                    | `distortion.corner_force.enable`              | 0 / 1                                                                                                     |
| `IMPY_BULK_VISC`                       | `regularization.bulk_visc.enable`             | 0 / 1                                                                                                     |
| `IMPY_HOURGLASS`                       | `regularization.hourglass_control`            | `off` / `viscous` / `physical` / `material`                                                               |
| `IMPY_VTK`                             | `output.vtk.enable`                           | 0 / 1                                                                                                     |
| `IMPY_ARCHIVE_SOURCES`                 | `output.archive_sources`                      | 0 / 1                                                                                                     |
| `IMPY_MON_EVERY`                       | `output.mon_every`                            | positive integer                                                                                          |
| `IMPY_THREADS`                         | `execution.threads`                           | positive integer                                                                                          |
| `IMPY_TIMESTEP_TERMS`                  | `debug.timestep_terms`                        | 0 / 1                                                                                                     |
| `IMPY_EVENT_TIMERS`                    | `debug.event_timers`                          | nonnegative slot count                                                                                    |
| `IMPY_USE_CPP`                         | `execution.use_cpp`                           | 0 / 1 (MPI requires 1)                                                                                    |
| `IMPY_USE_MPI`                         | `parallel.use_mpi`                            | 0 / 1                                                                                                     |
| `IMPY_CONTACT_QUERY_BATCH`             | `parallel.contact.query_batch`                | positive integer                                                                                          |
| `IMPY_CONTACT_MAX_CONCURRENT_MESSAGES` | `parallel.contact.max_concurrent_messages`    | positive integer                                                                                          |
| `IMPY_CONTACT_BALANCE_INTERVAL`        | `parallel.contact.balance_interval`           | nonnegative integer                                                                                       |
| `IMPY_CONTACT_REPLY_THREADS`           | `parallel.contact.reply_threads`              | positive integer                                                                                          |
| `IMPY_CONTACT_CORE_LENDING`            | `parallel.lending.contact`                    | `off` / `lend`                                                                                            |
| `IMPY_CONTACT_MIN_REQUEST_BYTES`       | `parallel.lending.min_request_bytes`          | nonnegative integer                                                                                       |
| `IMPY_CONSTITUTIVE_CORE_LENDING`       | `parallel.lending.constitutive`               | `off` / `lend`                                                                                            |
| `IMPY_PARTITION`                       | `parallel.partition.method`                   | `dolfinx` / `gp`                                                                                          |
| `IMPY_PARTITION_EDGES`                 | `parallel.partition.gp.edges`                 | `unit` / `shared_vertices`                                                                                |
| `IMPY_PARTITION_FOCUS_RADIUS`          | `parallel.partition.gp.focus_radius`          | metres                                                                                                    |
| `IMPY_PARTITION_FOCUS_WEIGHT`          | `parallel.partition.gp.focus_weight`          | number >= 1                                                                                               |
| `IMPY_PARTITION_BULLET_WEIGHT`         | `parallel.partition.gp.bullet_weight`         | number >= 1                                                                                               |
| `IMPY_PARTITION_BULLET_FRONT`          | `parallel.partition.gp.bullet_front`          | metres                                                                                                    |
| `IMPY_PARTITION_CLASSES`               | `parallel.partition.gp.classes`               | comma-separated class names                                                                               |
| `IMPY_GC_MODE`                         | `execution.gc.mode`                           | `none` / `freeze` / `freeze_periodic`                                                                     |
| `IMPY_GC_REFREEZE_STEPS`               | `execution.gc.refreeze_steps`                 | positive integer                                                                                          |
| `IMPY_STORE_STRAIN_TENSORS`            | `debug.store_strain_tensors`                  | 0 / 1                                                                                                     |
| `IMPY_FRIC_DEBUG`                      | `debug.fric_debug`                            | 0 / 1                                                                                                     |
| `IMPY_KINK_DIAGNOSTIC`                 | `debug.kink_diagnostic`                       | 0 / 1                                                                                                     |
| `IMPY_DC_DEBUG`                        | `debug.dc_debug`                              | 0 / 1                                                                                                     |
| `IMPY_PD_PROBE`                        | `debug.pd_probe`                              | 0 / 1                                                                                                     |
| `IMPY_OPPOSITE_OVERLAP`                | `debug.opposite_overlap`                      | 0 / 1                                                                                                     |
| `IMPY_RESIDUE_DUMP_STEP`               | `debug.residue_dump_step`                     | integer >= -1                                                                                             |
| `OMP_WAIT_POLICY`                      | `execution.omp_wait_policy`                   | `ACTIVE` / `PASSIVE`                                                                                      |

#### Runtime settings outside the configuration

- The CLI pins BLAS to one thread (`BLIS_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`). Use `execution.threads` for
  serial native OpenMP kernels.
- `IMPY_CONTACT_REPLY_POOL` and `GOMP_SPINCOUNT` affect
  [reply teams and lending](#reply-teams-and-core-lending).
- At import, `IMPY_CONTACT_FACE_RECHECK=1` tells the native module to
  recompute reused contact-face results and stop on a mismatch.
- `IMPY_METIS_PREFIX` sets the METIS prefix for `gp`. It must contain
  `include/metis.h` and `lib/libmetis.so`. If the variable is unset, IMPPY
  tries the Python environment's prefix first, then PETSc's
  `$PETSC_DIR/$PETSC_ARCH`.

Keep `IMPY_CONTACT_REPLY_POOL`, `GOMP_SPINCOUNT` and
`IMPY_CONTACT_FACE_RECHECK` in your job script. Run files omit them.

#### Rejected variables

Unknown `IMPY_*` names fail validation. The error suggests a nearby name
when available. `IMPY_BUILD_JOBS` is a build setting accepted at runtime.

Unset these variables for unavailable models and fixed options. Even `0`
causes rejection.

`IMPY_SPIN_LIMIT`, `IMPY_DC_REST`, `IMPY_PAIR_NORMAL`,
`IMPY_CONTACT_REFRESH_SHADOW`, `IMPY_CONTACT_SURFACE_SHADOW`,
`IMPY_CONTACT_CONTROLLER_SHADOW`, `IMPY_DELETION_SNAPSHOT_TRIPWIRE`, `IMPY_DCF`,
`IMPY_KN_SCALE`, `IMPY_DISTRIBUTED`, `IMPY_MPI_MIN_ITEMS`,
`IMPY_PARTITION_WORK_FILE`, `IMPY_FORWARD_SLAVE_ZONE`,
`IMPY_EXPOSE_INTERIOR`, `IMPY_TAUMAX`, `IMPY_OVERLAP_OFFSET`, `IMPY_KN_MODE`,
`IMPY_CONTACT_CAP`, `IMPY_FORCE_INTEGRATOR`, `IMPY_MASS_ASSEMBLY`,
`IMPY_THREADS_PER_RANK`, `IMPY_MPI_CONTACT_MODE`, `IMPY_H_DIVISOR` and
`IMPY_DEBUG_NORMS`. Where a replacement exists, the rejection message names
it.

### Cross-parameter checks

IMPPY checks finite numeric values and field ranges even when a feature
is inactive. The following relations also apply.

| Group                                              | Required relation                                                                                     |
| -------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| [Volume limits](#limits)                           | `0 < j_min <= j_inv_min <= j_gp_abort < j_comp_min <= validity_j_min <= 1`                            |
| [Stretch limits](#limits)                          | `0 < sigma_gp_abort < validity_sigma_min <= 1`                                                        |
| [Geometric removal](#erosion), when enabled        | `limits.abort.cell_jacobian_min < erosion.geometric.j_min < 1`                                        |
| [DC](#distortion), including inactive coefficients | `0 <= dc_r < dc_r_act <= 1` and `0 < dc_d_floor < dc_r_act - dc_r`. Corner force also needs `dc_r>0`. |

For mode dependencies, see the [compatibility tables](configuration_index.md#compatibility-and-activation).

### Fixed implementation choices

- The driver uses first-order vertex displacement elements.
- Contact includes newly exposed boundary faces, uses uncapped penalty forces
  without added contact inertia, and starts an unswept initial overlap
  unloaded.
- MPI needs native kernels and uses one base OpenMP thread per rank.
  Lending can temporarily borrow other ranks' CPUs. BLAS stays at one thread.
- The finite-field checks and the arithmetic safeguards cannot be disabled.

## Python API and execution flow

See the [Python launch and coupling examples](python_api.md) and
[complete script with MPI and output](../../demo/imppy/gmsh_dolfiny/contact_api.py).

### Build the configuration

1. Read the input pair and environment with
   `inputs = ConfigInput.load(standard, advanced_json=advanced)`.
2. Call `prepare_native_runtime(inputs.parallel)` before importing NumPy,
   DOLFINx or MPI.
3. Call `cfg = build_config(inputs=inputs)`. It copies the snapshot,
   resolves presets and forced values, derives properties and validates
   `Config`. Treat the frozen records and their mutable arrays and
   dictionaries as read-only.

### Step, finish and write output

Pass a prepared `GmshMesh` to
`ExplicitSolver(cfg, mesh, fixed_boundary=cfg.clamped_boundaries)`.
Omitting `fixed_boundary` selects the literal group `"clamp"`. Nodal arrays
are component-major, shaped `(3, local_vertices)` or flattened to length
`3*local_vertices`. They may include ghosts. Body labels are 0 for target
and 1 for projectile.

1. Repeat `advance(target)` toward the same absolute time in seconds.
   Each call attempts **one interval** and returns its accepted duration.
   Use the same configuration, mode and target on every MPI rank.
2. Call `RunOutput.step()` after each accepted advance and `observe()` at
   the desired cadence. Output calls leave scheduling to the caller.
3. Call `finish()` to close endpoint work without advancing time or
   updating material. Successful closure is idempotent. Refresh an already
   observed endpoint with `observe(replace_last=True)`, otherwise use
   `observe()`.
4. Close output on every rank before releasing the mesh, including on
   failure. After an interrupted trial, use `close(accepted_state=False)`
   to suppress live tail sampling.

**Failures.** On an ordinary step or `finish()` exception, the API default
`failure_handling="restore"` rolls back in-memory state only. Diagnostic
writes remain. The CLI uses `"invalidate"`, making live state unavailable
after failure. Pre-step errors and agreed `StopRequested` requests leave
accepted state usable. Handle asynchronous interruptions in the application.

<a id="terminal-momentum-balance"></a>

**Observations.** `observation()` summarizes endpoint displacement,
staggered velocity and contact at its own sample time. Neither
`observation()` nor `finish()` creates a terminal status. See the driver's
[momentum assessment](output.md#momentum-balance) for terminal coverage.

### Sample frames yourself

`FrameSampler.sample()` returns local point and cell dictionaries.
Some values are live views. Copy arrays you keep across advances.
The collective writer copies owned rows before asynchronous I/O.
Serial `VTKHDFOutput` accepts canonical global arrays without MPI.
See [output time levels and schemas](output.md#observation-times-and-meanings).
