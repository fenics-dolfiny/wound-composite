# Configuration reference

This page explains how to describe a case to IMPPY. It has four parts:

1. [Writing a case](#writing-a-case): the input pair, the main modeling
   choices, supplying a mesh and tuning safeguards.
2. [Parameters by section](#parameters-by-section): every public parameter,
   with its default and its meaning.
3. [Overrides and checks](#overrides-and-checks): environment variables and
   the rules that tie parameters together.
4. [Python API and execution flow](#python-api-and-execution-flow): driving
   the solver from your own script.

Two companion pages complete it. The
[configuration index](configuration_index.md) lists every field with its
default and the file it belongs in, and its
[compatibility tables](configuration_index.md#compatibility-and-activation)
say which options work together.

<a id="terms-used-in-this-manual"></a>

The [glossary](concepts.md#glossary) defines
the terms and abbreviations used here.

<a id="navigation"></a>

**Sections:**
[`model`](#model) · [`time`](#time) · [`scenario`](#scenario) · [`benchmark`](#benchmark) · [`geometry`](#geometry) · [`mesh`](#mesh) · [`materials`](#materials) · [`contact`](#contact) · [`erosion`](#erosion) · [`limits`](#limits) · [`distortion`](#distortion) · [`regularization`](#regularization) · [`output`](#output) · [`execution`](#execution) · [`parallel`](#parallel) · [`solvers`](#solvers) · [`debug`](#debug)

The public names and their availability are defined by the
[input map and release rules](../../imppy/config_public.json); the
[configuration loader](../../imppy/config.py) resolves and validates them. A row
marked **Reference only** is an accepted input that the templates leave out.

## Writing a case

### Prepare an input

A case is an _input pair_: a standard file for the settings most cases
change, and an advanced file for numerical and execution settings. Copy the
[standard](../../demo/imppy/config.template.json) and
[advanced](../../demo/imppy/config.advanced.template.json) templates, or start from an
[example pair](../../demo/imppy/README.md).

The pair follows five rules:

- **Both files are required.** An advanced file that contains only `{}` adds
  nothing, and the two paths must differ.
- **Two files, one configuration.** Both files share one tree of sections. A
  field may go in either file, but only once: defining it in both is
  rejected, even when the two values agree or one of them is `null`. The
  templates put a feature's switch in the standard file and its coefficients
  under the same path in the advanced file, for example
  `model.thermal.enable` and `model.thermal.beta`.
- **JSON with comments.** `//` and `/* */` comments are accepted; trailing
  commas are not. A name that starts with `_` is ignored metadata.
- **Strict types.** Write switches as `true` or `false` and numbers as
  numbers, without quotes. A boolean is not a number, and an integer setting
  needs an integer literal (`4`, not `4.0`).
- **SI units**, unless a parameter row says otherwise.

Before you run, let IMPPY resolve and check the pair:

```sh
cp demo/imppy/config.template.json case.json
cp demo/imppy/config.advanced.template.json case.advanced.json
python -B -m imppy.tools.dump_config --config case.json --advanced-config case.advanced.json
```

The dump, like the `config` entry of `run_setup.json`, uses _internal_ names,
which differ from the input names. For example, `model.damage.enable` becomes
`limits.enable_damage`, `execution.threads` becomes `output.threads`, and
`benchmark.case` becomes the boolean `scenario.taylor`. The
[input map](../../imppy/config_public.json) lists every correspondence. Use the
dump to inspect a case, never as a template: neither it nor the
[internal defaults](../../imppy/config_defaults.json) is an input file.

The templates select serial execution. `execution.use_cpp=null` chooses
Python kernels in serial and native kernels under MPI; set it to `true` for a
larger serial case. An MPI run also needs `parallel.use_mpi=true` and the
[MPI launch](../installation.md#mpi-execution).

### Defaults, presets and null

A field you omit keeps its default, or the value of the preset you selected.

**The tables show base library defaults**, before any preset or override. The
templates select the same mechanics as the defaults: target damage with
deletion at the first failed point, no projectile damage, geometric and
collapse removal on, and distortion control off.
[Choosing a model path](#choosing-a-model-path) describes the resulting model.

**Presets fill what you leave unspecified** in the projectile geometry, the
materials and the assembly. An explicit non-null value always wins over the
preset. Environment overrides and the values that Taylor mode and MPI force
have their own [precedence](#environment-overrides).

**`null` is not the same as omitting a field or setting it to `false`.** Only
nullable fields accept it, and its meaning belongs to the field:

| Setting                                                                                                                         | Meaning of `null`                                                                                                                                                                               |
| ------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Projectile dimensions, nose type, fallback impact coordinates, material cards and the assembly profile controls marked nullable | Use the default or the selected preset. For example, `geometry.bullet.preset="b32core"` selects its radius when `geometry.bullet.radius` is omitted or `null`; an explicit radius overrides it. |
| `execution.use_cpp`                                                                                                             | Python kernels in serial; native kernels under MPI. An explicit `false` is rejected under MPI.                                                                                                  |
| `time.contact_cfl`                                                                                                              | Bound the step from the assembled contact stiffness and damping rows. Contact stays active. A number adds the pair and bulk-viscosity wave limits.                                              |
| `time.dt_composite.work_residual_limit`                                                                                         | Derive the work limit from the initial kinetic energy when the composite controller is enabled ([`time`](#time)).                                                                               |
| `geometry.impact.bullets`                                                                                                       | Use one projectile at the fallback impact coordinates. An explicit list defines the instances.                                                                                                  |
| `erosion.geometric.erode_folded_bullet_cells`                                                                                   | Apply the [projectile-fold rule](#projectile-fold-rule) automatically wherever it is in scope.                                                                                                  |

The other nullable settings, including the mesh refinement zones and the
garbage-collection interval, are explained in their parameter rows.

### Driver options

The command-line driver, `python -m imppy`, takes the pair and an output
directory, plus a few optional controls. `--help` prints the same list.

| Driver option            | Required | Meaning                                                                                                                                       |
| ------------------------ | -------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `--config PATH`          | yes      | Standard input file.                                                                                                                          |
| `--advanced-config PATH` | yes      | Advanced input file; a file containing `{}` adds no overrides.                                                                                |
| `--output DIR`           | yes      | Result directory; it must not exist yet.                                                                                                      |
| `--mesh PATH`            | no       | Tagged Gmsh mesh to read. Without it, the driver generates the configured geometry.                                                           |
| `--mesh-size METRES`     | no       | Far-field target size of a generated mesh; rejected with `--mesh`.                                                                            |
| `--maximum-dt SECONDS`   | no       | An additional upper limit on the step size.                                                                                                   |
| `--fixed-boundary NAMES` | no       | A surface group, or a `\|` union of groups, that replaces the configured clamp.                                                               |
| `--wall-limit SECONDS`   | no       | Wall time from driver start after which every rank stops at the next step boundary ([time limits](../installation.md#time-limits-and-stops)). |
| `--traceback`            | no       | Print the full Python traceback when a configuration is rejected.                                                                             |

- Omit `--mesh` and `--fixed-boundary` to use the configured geometry and
  supports. An explicitly empty value for either is rejected.
- The size, step and wall-limit arguments must be finite and positive.
- Quote a boundary union in a shell, for example
  `--fixed-boundary 'left|right'`.
- `--mesh-size METRES` is an absolute far-field size that overrides
  `mesh.plate.h_outer_factor`. It changes the sizing request and keeps the
  local refinement you specified.

These options can change the problem or its resolution, and they are not
part of the input pair. `run_setup.json` records them under `command_line`:
`maximum_dt`, `mesh_size`, `wall_limit`, whether the mesh was provided or
generated, and the resolved fixed boundary. Read them together with the
resolved configuration.

### Choosing a model path

A _model path_ is the combination of four choices: the integration rule, the
stabilization, the distortion control and the removal rules. Together they
decide what the numerical model is, so settle them before you tune execution.

#### The starting path

The library defaults and the templates select the path below. The
[Al2024 and Armox example pairs](../../demo/imppy/README.md) use it too, and add
native MPI execution.

| Choice                   | Starting settings                                                                                                                                                                                                               | What you get                                                                                                                                                               |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Material and integration | `model.constitutive_model="hypo"`, `model.stress_rate="gn"`, `model.irs_order=1`, `regularization.hourglass_control="off"`                                                                                                      | Green–Naghdi J2 plasticity, with 8 material points per HEX8 and 6 per WEDGE6.                                                                                              |
| Distortion               | `distortion.dc_mode="off"`, `distortion.dc_cell=false`, `distortion.corner_force.enable=false`                                                                                                                                  | No distortion-control solve. The hard geometry checks stay active.                                                                                                         |
| Damage and removal       | Target damage on, projectile damage off; element deletion on at one failed point; `erosion.collapse_deletion.enable=true`, `bodies="both"`; `erosion.geometric.enable=true`, `bodies="plate"`, `erode_folded_bullet_cells=null` | Removal of failed target cells, of geometrically distorted target cells and of collapsed cells on both bodies. The automatic rule also removes confirmed projectile folds. |
| Contact                  | `contact.role="bullet_slave"`, `contact.friction.mu=0.3`, `contact.damping_ratio=0`                                                                                                                                             | Projectile nodes act against target faces. Reassess `contact.kn_beta` for each material, mesh and geometry.                                                                |
| Viscosity and thermal    | Bulk viscosity on, thermal off                                                                                                                                                                                                  | Volumetric damping; no heating from plastic work.                                                                                                                          |

This path keeps a run going by deleting cells. Numerical removal can delete
material that has not failed; it changes the energy and the contact surfaces,
and the inertia it leaves behind follows the orphan-node treatment.

The shipped 854 m/s impact pairs select `B32APICORE`, which declares no
fracture model. Its projectile stays elastoplastic. Deleting projectile cells by
_damage_ requires a complete fracture card; removing them by the numerical
geometric and collapse rules does not.

#### Alternatives

The templates and the shipped examples keep `distortion.dc_cell=false`. Each
alternative below replaces one part of the starting path.

| Alternative                   | What to change                                                                                                                                                                  | Trade-off                                                                                                                                                                                                                             |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Whole-cell correction         | Set `distortion.dc_mode="impulse"`, `distortion.dc_cell=true`, `distortion.dc_bodies="both"`; disable `erosion.collapse_deletion.enable` and `erosion.geometric.enable`.        | Corrects velocities instead of numerically deleting distorted cells; target damage deletion stays on. The run stops if the bounded solve finds no admissible correction. Cost grows with active constraints.                          |
| Target-only correction        | Set `distortion.dc_mode="impulse"`, `distortion.dc_cell=true`, `distortion.dc_bodies="plate"`, `erosion.geometric.bodies="bullet"`; disable `erosion.collapse_deletion.enable`. | Corrects the target and removes distorted projectile material. The body-selection requirements of the compatibility table still apply.                                                                                                |
| One-point integration         | Set `model.irs_order=0` and `execution.use_cpp=true`. HEX8 and WEDGE6 cells also need a supported hourglass law; a TET4-only mesh has no hourglass modes.                       | Fewer material updates. Where stabilization is needed it adds work and step-size restrictions. `material` hourglass requires hypo/GN with thermal off; `physical` has coupled-mode limitations. Compare against standard integration. |
| Higher integration or `hyper` | Select the formulation first, then compare the cost.                                                                                                                            | More material work, or a different stiffness bound, can shorten the steps. Neither choice promises a speedup.                                                                                                                         |

Whatever you choose, keep three points in mind:

- The [compatibility rules](configuration_index.md#compatibility-and-activation)
  and the [conditions that stop a run](output.md#conditions-that-stop-a-run)
  apply to every path.
- A larger solve budget cannot repair an incompatible formulation, and it
  cannot guarantee an admissible cell.
- Changing removal or stabilization changes the numerical model. Inspect its
  work terms, and test how sensitive your response is to the change.

### Execution and cost

Use the native kernels for anything beyond a small serial check. MPI needs at
least three ranks; the [installation guide](../installation.md#mpi-execution)
covers binding and lending.

Cost grows with the model in predictable ways:

- More cells increase the startup time and the work per step.
- More workers help only while the load stays balanced and communication
  stays cheap.
- Several projectiles add refinement regions. They share one shape, material
  and speed, and they must stay apart, because IMPPY has no
  projectile-to-projectile contact.

To estimate the cost of a long run before you commit to it:

1. Shorten the case with `IMPY_TEND`, in seconds, to a window that includes
   contact.
2. Read the initialization time and the loop time separately in
   `run_status.json`.
3. Estimate the remaining steps from the recent accepted step sizes, leaving
   out the final, clipped one.
4. Multiply by a representative loop cost per step.

Treat the result as an estimate: contact, correction, removal and step-size
changes can all move it. A larger `output.mon_every` reduces the observation
work, but keep enough samples to assess the result.

### Supply a mesh

Pass `--mesh PATH` to run on your own mesh instead of the generated one. The
reader uses Gmsh to decode the file and then checks its volume and surface
groups. It takes the mesh as it is: it does not rescale, translate or rotate
it.

**Format and cells.** Write a new tagged mesh in Gmsh MSH 4.1, the format the
generator produces. Volume cells may be HEX8, WEDGE6 or TET4, with conforming
interfaces ([integration rules](theory.md#integration-over-the-cell)).
Higher-order cells, hanging nodes, and interfaces where one quadrilateral
meets two triangles are not supported.

**Placement.** Coordinates are in metres. Put the target's impact face at
z=0 and the projectile below it, in its intended initial position. Set the
gap you intend and inspect it: an intentional initial overlap starts unloaded
(through the onset offset).

**Node identity.** Nodes decide what is bonded and what can collide:

- An interface is bonded only when both sides share the same Gmsh nodes.
  Duplicate nodes at the same coordinates are not a bonded interface.
- Two bodies that should collide need distinct nodes, even where their
  coordinates coincide.

**Group names.** The importer matches group _names_, not numeric tags:

| Group                            | Kind    | Role                                                                                                                                                      |
| -------------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `plate`                          | volume  | Target region; takes the target card.                                                                                                                     |
| `bullet`                         | volume  | Projectile region; takes the projectile card.                                                                                                             |
| `flange`, `shaft`                | volume  | Further target regions with `geometry.target="assembly"`.                                                                                                 |
| `projectile_instance_<n>`        | volume  | Optional; identifies the nonnegative projectile instance n and contains only `bullet` entities.                                                           |
| `left`, `right`, `front`, `back` | surface | Default plate clamp; on generated plates x=−geometry.plate.lx/2, x=+geometry.plate.lx/2, y=+geometry.plate.ly/2 and y=−geometry.plate.ly/2, respectively. |
| `bottom`                         | surface | Plate impact face at z=0; Taylor mode also fixes it.                                                                                                      |
| `top`                            | surface | Plate face at z=geometry.plate.thickness on generated plates.                                                                                             |
| `lateral`                        | surface | Default assembly clamp.                                                                                                                                   |
| `bottom_outer`                   | surface | Assembly impact face.                                                                                                                                     |

A few rules govern the groups:

- Every volume entity belongs to exactly one material group, and the names
  must be unambiguous.
- The material group names select the target and projectile cards. An
  arbitrary region label does not create a new material card.
- Surface group names must match the configured boundary selection, or the
  union you pass through `--fixed-boundary`, and the selected fixed-boundary
  surfaces must exist.
- Contact surfaces are extracted from the actual boundary of the volume.
  Surface groups alone do not define a collision interface.

**Several projectiles.** Label every projectile cell with its
`projectile_instance_<n>` group, using the indices of the configured instance
list. Instance groups do not replace the material group. The list's
orientations and the common `scenario.v_bullet` set the initial velocity: the
speed times the normalized rear-to-tip axis, which is +z for a normal shot.
Changing a geometry axis in the input therefore changes the velocity, not the
coordinates of your mesh.

**What the configuration still controls.** With `--mesh`, the CAD
subdivision, size and shape settings no longer generate anything. The
configuration still selects the material cards, the projectile's initial
speed, orientation and instance identity, the target, contact and boundary
options, the quadrature, the probes, the controls and the output. Give
geometry and probe dimensions that agree with your mesh: the fixed reference
plate probe must intersect a region that contains material points.

**Checks at import.** The importer verifies on its own that every reference
cell map is positive, and it derives the actual geometry and stability scales
from the mesh. It does not repair a reference map that is unresolved,
degenerate or sign-changing by relabeling vertices.

### Changing safeguards deliberately

For a perforation study, start from a shipped plate-impact pair, then replace
its material cards and its discretization with choices you can justify for
your case. Choose the integration, the stabilization and the treatment of
distorted material (keep it or remove it) together. Numerical geometric and
collapse removal is a modeling choice of its own, separate from the fracture
model.

When a run misbehaves, the temptation is to loosen whatever stopped it. The
table says what each family of settings is for, and what to look at before
you change it.

| Settings                                                             | Guidance                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| -------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Mesh, integration rule, hourglass control                            | Resolve bending, localization and contact geometry by refining the mesh or the integration. With one-point integration, judge the stabilization by its work and by the response, not by the runtime alone.                                                                                                                                                                                                                                                     |
| `time.cfl_safety`, `time.contact_cfl`, `step_growth`, `--maximum-dt` | Refine the step and compare the response and the work terms. Keep the operator acceptance checks. A smaller step can reduce the temporal error; a larger one must be justified by resolution measurements.                                                                                                                                                                                                                                                     |
| `time.dt_min_factor`                                                 | A stop at the floor reports a collapsing step size. Find the geometry or operator that limits the step before you lower the allowed fraction.                                                                                                                                                                                                                                                                                                                  |
| `limits.report.energy_closure_tol`, assessment CFL thresholds        | Raising a threshold changes the label, not the trajectory or its accuracy. Look at the underlying maximum and its coverage.                                                                                                                                                                                                                                                                                                                                    |
| Contact `kn_beta`, friction and damping                              | State what enforcement or response you require, and check the penalty sensitivity and the step-size sensitivity separately. Damping changes the contact law; it does not fix a wrong contact surface or a missing collision primitive.                                                                                                                                                                                                                         |
| Material-point and cell abort limits, whole-cell check depth         | Investigate the cell geometry and the conditioning of its map. More depth can decide more cells, at a cost; weaker margins accept less reliable cells.                                                                                                                                                                                                                                                                                                         |
| Advisory `validity_*` thresholds                                     | Set them for your analysis. A crossing is reported and never stops a run.                                                                                                                                                                                                                                                                                                                                                                                      |
| Damage, geometric and collapse removal, orphan treatment             | Check the deleted mass, energy and momentum, and the contact surface that results. Removing unfailed material, or retaining numerical inertia, changes the model.                                                                                                                                                                                                                                                                                              |
| DC, barrier and corner parameters                                    | Check the active constraints, the control work, the geometry and the sensitivity of the response. Switching a controller off can expose folds.                                                                                                                                                                                                                                                                                                                 |
| Iteration limits and tolerances                                      | Raise a limit when a valid, well-conditioned solve needs more work. Loosening a tolerance changes the numerical error.                                                                                                                                                                                                                                                                                                                                         |
| DC execution switches                                                | The `distortion.impulse.speed.*` switches keep the acceptance checks. Consider `fast_rows` and `scan_prefilter` when whole-cell correction takes a large share of the step time; `colour_deferred_completion` for MPI runs with many colour collectives per sweep; and `coarse_persistent_worker` when the impulse solve often falls back to coarse proposals. Compare `timing.mean_loop_ms_per_accepted_increment` on short runs with and without the switch. |

## Parameters by section

Each section below is one top-level section of the input files. The tables
give every parameter's base default
([what "base" means](#defaults-presets-and-null)) and what the parameter
does. The [field index](configuration_index.md#input-field-index) says which
template carries each field.

### `model`

The `model` section selects the material formulation and its integration
rule, and switches thermal coupling and damage on or off.

| Parameter                            | Default   | Meaning                                                                                                                                                                                                                                                                                                                                                                |
| ------------------------------------ | --------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model.irs_order`                    | `1`       | Material integration rule: `0` is one-point, `1` standard and `2` higher quadrature ([point counts and mass rule](theory.md#integration-over-the-cell)). The displacement degree and the mass integration stay the same. One-point integration requires native kernels, and one-point HEX8 or WEDGE6 cells with hourglass control off are rejected at mesh validation. |
| `model.constitutive_model`           | `"hypo"`  | `hypo` is objective-rate J2 plasticity; `hyper` is multiplicative elastoplasticity. Both use Johnson–Cook strength and the same damage law; their stored-energy and pressure laws differ ([constitutive formulations](theory.md#constitutive-update)).                                                                                                                 |
| `model.stress_rate`                  | `"gn"`    | Stress transport of the `hypo` model: Green–Naghdi (`gn`) or Jaumann (`jaumann`). `hyper` ignores it ([objective trial stress](theory.md#objective-trial-stress)).                                                                                                                                                                                                     |
| `model.thermal.enable`               | `false`   | Level 1 thermal coupling: adiabatic heating, with Johnson–Cook strength and damage evaluated at the temperature accepted at the start of each step.                                                                                                                                                                                                                    |
| `model.thermal.dilatation`           | `false`   | Level 2: adds thermal expansion. Requires `model.thermal.enable=true` and a `thermal.alpha` entry on both selected cards ([pressure laws](theory.md#strength-return-and-pressure)).                                                                                                                                                                                    |
| `model.thermal.beta`                 | `1.0`     | Fraction of the plastic work deposited as heat, in [0,1]. Thermal expansion also allows a reversible exchange of energy ([thermal evolution](theory.md#thermal-evolution)).                                                                                                                                                                                            |
| `model.thermal.damage_heat_fraction` | `0.0`     | Fraction of the released damage energy converted to heat, in [0,1]. It acts only with damage enabled.                                                                                                                                                                                                                                                                  |
| `model.thermal.theta_max`            | `0.99`    | Cap on the homologous temperature, in (0,1). It limits the Johnson–Cook thermal-softening factor; a card with `m=0` keeps a factor of one. The melt treatment is triggered by the raw temperature, not by this cap.                                                                                                                                                    |
| `model.thermal.melt_treatment`       | `"abort"` | Response when a material point reaches melt: `abort` stops the run, and `damage` applies the degradation surrogate to eligible points ([Melt handling](#melt-handling)).                                                                                                                                                                                               |
| `model.damage.enable`                | `true`    | Ductile damage on both constitutive paths: Johnson–Cook initiation followed by fracture-energy evolution ([damage and removal](theory.md#damage-and-material-removal)). At least one damage-enabled deformable body must have a complete fracture card; the [catalogue](#material-card-catalogue) says how the other cards behave.                                     |
| `model.damage.bullet`                | `false`   | Projectile damage, under `model.damage.enable`. With `false` the projectile has no initiation, no damage evolution and no damage-driven deletion: it stays elastoplastic and needs no fracture-energy record, and `model_scope` records `BULLET_DAMAGE_DISABLED_BY_CONFIGURATION`.                                                                                     |

The default projectile card, `WELDOX460E`, has an incomplete fracture model.
With `model.damage.bullet=true` that input is rejected: keep
`model.damage.bullet=false`, or select a projectile card that is complete or
that declares no fracture model.

#### Thermal evolution

Enable `model.thermal.enable` for adiabatic heating with temperature-dependent
strength and damage. Add `model.thermal.dilatation` for thermal expansion.
The selected cards must provide the thermal data these options need
([compatibility](configuration_index.md#compatibility-and-activation)).

You can prepare the heating coefficients while heating is off; they take
effect only when it is enabled. Material points that evolve thermally are
also subject to the melt handling below.

#### Melt handling

With `model.thermal.enable=true`, an active material point can reach the
`Tmelt` of its card. `model.thermal.melt_treatment` selects what happens
then:

- `abort` (the default) rejects the step and stops the run.
- `damage` represents melting as damage of the solid. It raises the point's
  degradation to 1 when element deletion is enabled, or to 0.99 when it is
  not; whether the cell is removed still follows the deletion rule
  ([melt surrogate](theory.md#melt-as-damage)).

A point is **eligible** for the `damage` treatment when damage is enabled for
its body and its material card provides both the damage-initiation parameters
and the fracture-energy evolution. That means `model.damage.enable=true`,
plus `model.damage.bullet=true` for a projectile that evolves thermally.

Under `damage`, every thermally evolving body must meet these requirements,
or the input is rejected. Two bodies are exempt: a rigid projectile, and a
Taylor anvil without thermal-expansion coupling. If an active point outside
the eligible damage domain reaches `Tmelt` anyway, the step is rejected and
the run stops.

### `time`

The `time` section sets the end time and the rules that select each step
size.

| Parameter                               | Default | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                |
| --------------------------------------- | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `time.t_end`                            | `5e-05` | Requested end time of the simulation, in seconds.                                                                                                                                                                                                                                                                                                                                                                                      |
| `time.cfl_safety`                       | `0.9`   | Effective CFL safety factor, in (0,1). The coupled material/contact step stability condition uses `(2*CFL)^2`.                                                                                                                                                                                                                                                                                                                         |
| `time.contact_cfl`                      | `null`  | Contact contribution to the step limit, with nodal contact. `null` uses the current assembled stiffness and damping rows, and resolves the startup value to `cfl_safety`. A value in (0,1] adds the pair and bulk-viscosity wave upper limits.                                                                                                                                                                                         |
| `time.step_growth`                      | `true`  | After a reduction, offer the step a return toward the first accepted step size, within the dimensionless amplification budget `1/(1-CFL^2)`. The current ceiling must reach that target, and the remaining budget can shorten the final return. Changes of mass or activity cancel pending offers without refilling the budget. `false` gives step sizes that never increase ([explicit increment](theory.md#the-explicit-increment)). |
| `time.dt_min_factor`                    | `0.01`  | Smallest allowed step, as a fraction in (0,1] of the `initial_dt` defined below. The floor is fixed for the run. A smaller selected step stops the run; the check comes before the step is clipped to the end time.                                                                                                                                                                                                                    |
| `time.plastic_adaptive_dt.enable`       | `false` | Limit the next step from the largest equivalent-plastic-strain increment of the preceding one. `tol` and `reduce_min` below apply only when this is enabled.                                                                                                                                                                                                                                                                           |
| `time.plastic_adaptive_dt.tol`          | `0.001` | Positive absolute tolerance on the plastic increment per step (dimensionless).                                                                                                                                                                                                                                                                                                                                                         |
| `time.plastic_adaptive_dt.reduce_min`   | `0.05`  | Smallest reduction factor of one adaptive shrink, in (0,1] (dimensionless).                                                                                                                                                                                                                                                                                                                                                            |
| `time.dt_composite.enable`              | `false` | Limit the step by extrapolating the smoothed rate of the closed-level work-split residual toward t_end, and comparing it with `time.dt_composite.work_residual_limit`. The residual is the one reported as `work_balance_residual_max`, in joules. This is not a local truncation-error bound. Reaching the limit stops the run with `work residual limit reached`.                                                                    |
| `time.dt_composite.work_residual_limit` | `null`  | Positive limit in joules, read only with `time.dt_composite.enable=true`. `null` uses `0.8*max(0.02*initial_kinetic_energy,0.5 J)`; these constants are not derived from the case.                                                                                                                                                                                                                                                     |

#### How the step is selected

**The floor.** At solver construction, `initial_dt` is the smallest of three
values: the reference-wave interval of the actual mesh, the startup contact
limit and, when you supply it, `--maximum-dt`. The floor is
`time.dt_min_factor * initial_dt`. It is set at that moment, before any
end-time clipping or later step selection, and it stays fixed while stepping.
The resolved `mesh.target_dt_impact` and `mesh.target_dt_far` values are
sizing estimates made before meshing.

**The step check.** Let $`\gamma`$ be the dimensionless safety factor
`time.cfl_safety`, with $`0\lt \gamma\lt 1`$. In either `time.contact_cfl`
mode, the current operators must satisfy $`qL+2hP\le(2\gamma)^2`$, where
$`h=(\Delta t_{n-1}+\Delta t_n)/2`$ and $`q=h\Delta t_n`$. Here $`L`$
collects the element, the selected barrier or corner-force, and the contact
comparison contributions, in s⁻²; $`P`$ collects the numerical and contact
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

The `scenario` section sets the impact speed and the optional
rigid-projectile mode.

| Parameter                             | Default | Meaning                                                                                                                                                                    |
| ------------------------------------- | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scenario.v_bullet`                   | `500.0` | Impact speed along the projectile axis, in m/s; positive.                                                                                                                  |
| `scenario.rigid_bullet.enable`        | `false` | Make the projectile rigid by projecting its nodal velocities onto rigid-body motion. Available in serial with a single projectile; rejected in Taylor mode.                |
| `scenario.rigid_bullet.mass_override` | `0.0`   | Point-mass override in kg, for the serial rigid-projectile mode only. Zero uses the mass assembled from the mesh; a nonzero value is rejected for a deformable projectile. |
| `scenario.rigid_bullet.kin_contact`   | `true`  | Velocity-level contact arrest. It applies only with `scenario.rigid_bullet.enable`.                                                                                        |

### `benchmark`

| Parameter        | Default  | Meaning                                                 |
| ---------------- | -------- | ------------------------------------------------------- |
| `benchmark.case` | `"none"` | `"taylor"` selects the Taylor-bar mode described below. |

#### Taylor cross-check

`benchmark.case="taylor"` sets up a Taylor-bar impact: a flat-nosed
deformable projectile against the elastic `TAYLOR_PLATE` anvil.

The mode sets some values for you:

- It forces a flat nose and a friction coefficient of 0.05 (see
  [precedence](#environment-overrides)).
- It selects a TAYLOR_PLATE anvil whose struck face (`bottom`) and sides are
  fixed. Any other explicit target card is rejected, and `--fixed-boundary`
  overrides the supports.

It needs the rest from you:

- A deformable single projectile, a plate target, and a dedicated mesh and
  input for the bar dimensions and the end time.
- `erosion.geometric.enable` disabled.
- Damage settings that fit the anvil. Its card declares no fracture model, so
  the default damage settings (`model.damage.enable=true` with
  `model.damage.bullet=false`) are rejected in this mode. Either set
  `model.damage.enable=false` and `erosion.element_deletion.enable=false`, or
  enable projectile damage with a complete projectile fracture card.

To read the result, check the rigid-wall condition from the anvil's
displacement and velocity, and read the energy reasons in `run_status.json`
as described under
[assessments at completion](output.md#assessments-at-completion). Bar
shortening is a quantitative comparison only when the geometry, material,
mesh and measurement time all match. Wilkins–Guinan, _Impact of cylinders on
a rigid boundary_,
[J. Appl. Phys. 44, 1200–1206 (1973)](https://doi.org/10.1063/1.1662328),
describes the general method.

### `geometry`

The `geometry` section gives the dimensions and the placement of the target
and of the projectiles. A mesh is either generated from these settings or
imported in Gmsh format ([Supply a mesh](#supply-a-mesh)).

The generated target is centred in x and y, with its first impact face at
z=0. The projectile starts below it and travels along its rear-to-tip axis
toward the target.

| Parameter                                                                                                                                    | Default                                                         | Meaning                                                                                                                                                                                                                                              |
| -------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `geometry.target`                                                                                                                            | `"plate"`                                                       | A single plate, or a bonded `"assembly"`. With the default post centres and profile flange radii, an assembly needs both plate sides to exceed 0.090 m for `two_flange` or 0.095 m for `four_flange`, so the default 0.08 × 0.1 m plate is rejected. |
| `geometry.plate.lx`, `geometry.plate.ly`, `geometry.plate.thickness`                                                                         | `0.08`, `0.1`, `0.004`                                          | Target extents and thickness, in metres.                                                                                                                                                                                                             |
| `geometry.bullet.preset`                                                                                                                     | `"legacy"`                                                      | `legacy` (a fixed name) is the hemispherical WELDOX460E preset; `b32core` is the conical B32 core preset ([preset table](#projectile-presets)).                                                                                                      |
| `geometry.bullet.radius`, `geometry.bullet.length`, `geometry.bullet.nose_type`, `geometry.bullet.nose_length`, `geometry.bullet.tip_radius` | preset-dependent                                                | Projectile radius, cylinder length, nose type, cone length and truncated-cone tip radius; lengths in metres. A cone needs a positive cone length and a positive tip radius, with the tip radius below the projectile radius.                         |
| `geometry.bullet.tip_truncation`                                                                                                             | `0.00015`                                                       | Truncation of a hemispherical nose, in metres: nonnegative and strictly below its radius. Cone and Taylor shapes do not use it.                                                                                                                      |
| `geometry.impact.x0`, `geometry.impact.y0`                                                                                                   | `0`, `0`                                                        | x and y position of a single projectile, in metres. Explicit values cannot accompany `geometry.impact.bullets`.                                                                                                                                      |
| `geometry.impact.tip_z`, `geometry.impact.tilt_deg`                                                                                          | `-0.0001`, `0`                                                  | Fallback tip standoff in metres, negative (below the impact face), and signed tilt from +z in degrees. A tilted projectile keeps the standoff at its highest vertex.                                                                                 |
| `geometry.impact.bullets`                                                                                                                    | `null`                                                          | `null` gives one projectile at the fallback coordinates. Otherwise a nonempty list of instances ([schema](#several-projectiles)).                                                                                                                    |
| `geometry.assembly.bushing_profile`                                                                                                          | `"two_flange"`                                                  | `two_flange` is a bonded two-flange stack. `four_flange` has four stepped flanges, with the plates placed by `plate_seating`.                                                                                                                        |
| `geometry.assembly.plate_seating`                                                                                                            | `"centered"`                                                    | `four_flange` only. `end_faces` bonds solid plates to the outer end disks of the bushing; `centered` and `inner_flange` hold holed plates within the flange-pair gaps. When unspecified, `four_flange` uses `end_faces`.                             |
| `geometry.assembly.flange_radius`                                                                                                            | `0.01`                                                          | Solid flange radius, in metres.                                                                                                                                                                                                                      |
| `geometry.assembly.shaft_radius`                                                                                                             | `0.004`                                                         | Solid post radius, in metres; smaller than the flange radius.                                                                                                                                                                                        |
| `geometry.assembly.flange_thickness`                                                                                                         | `0.004`                                                         | Thickness of each flange, in metres.                                                                                                                                                                                                                 |
| `geometry.assembly.shaft_length`                                                                                                             | `0.015`                                                         | Clear shaft length between the two flanges, or between the two inner flanges under `four_flange`, in metres.                                                                                                                                         |
| `geometry.assembly.flange_pair_gap`                                                                                                          | `0.005`                                                         | `four_flange`: clear gap within each end pair, in metres. Only `centered` and `inner_flange` require that the plate thickness does not exceed it.                                                                                                    |
| `geometry.assembly.centers`                                                                                                                  | `[[0.035,0.035],[0.035,-0.035],[-0.035,-0.035],[-0.035,0.035]]` | Absolute post centres, in metres.                                                                                                                                                                                                                    |

#### Several projectiles

List the instances in `geometry.impact.bullets`. All instances share one
shape, one material and one initial speed. Each entry accepts these keys:

| Key                    | Required | Meaning                                                                                                                                                                            |
| ---------------------- | -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `x`, `y`               | yes      | Finite numeric position of the instance.                                                                                                                                           |
| `z`                    | no       | Tip standoff; inherits `geometry.impact.tip_z` and must be negative.                                                                                                               |
| `tilt_deg`             | no       | Tilt; inherits the global tilt.                                                                                                                                                    |
| `azimuth_deg`          | no       | Azimuth, measured from +x toward +y; defaults to zero.                                                                                                                             |
| `r_factor`, `h_factor` | no       | In-plane target refinement radius and size, as multiples of `geometry.bullet.radius`. The defaults are `r_factor=2.5` and `h_factor=0.2`, and `0 < h_factor < r_factor` must hold. |

**Refinement zones.** With `mesh.refinement.zones` left `null`, each
projectile brings its own zone, and the default `h_factor=0.2` requests a
target size of one fifth of the projectile radius. An explicit
`mesh.refinement.zones` entry must contain **exactly** `x,y,r_factor,h_factor`,
with the same units and the same inequality, and every projectile tip
position (instance x, y) must lie in at least one of these zones. Refinement
requests may overlap, and the delivered edge sizes can differ from the
request.

**What refinement costs.** Refinement changes the nodal masses and the
contact stiffness, and it can lower the step. The startup step is capped by
`time.cfl_safety` × (shortest vertex distance of any deformable body,
projectile included) / `c_wave` (the plate speed for a rigid projectile), and
by the element stiffness bound. Changing the mesh also changes the floor
that `time.dt_min_factor` sets relative to startup; that floor then stays
fixed during the run.

This example places two projectiles in one refinement zone:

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

Use it as a standard input with an empty advanced file, or merge it into an
input pair whose `geometry.impact.x0`/`y0` are null or omitted.

#### Projectile presets

A preset fills the projectile values you leave `null`. The nose types are
`hemi` and `cone`.

| Projectile preset |   Radius | Cylinder length | Nose   |    Cone length |     Tip radius | Projectile card |
| ----------------- | -------: | --------------: | ------ | -------------: | -------------: | --------------- |
| `legacy`          |  0.005 m |        0.0219 m | `hemi` | not applicable | not applicable | WELDOX460E      |
| `b32core`         | 0.0031 m |        0.0202 m | `cone` |        0.008 m |       0.0006 m | B32APICORE      |

A preset does not resize the target. The projectile radius around its impact
point must fit strictly inside the plate, and so must every flange; a case
that breaks either rule is rejected, as are overlapping flanges.

#### Assembly dimensions

These settings apply when `geometry.target="assembly"`. A profile value left
`null` inherits the value below; the end-pair gap is an ordinary default.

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

The `mesh` section controls the discretization of the generated geometry.

| Parameter                                                                                            | Default                  | Meaning                                                                                                                                                                                                                                                                                                                       |
| ---------------------------------------------------------------------------------------------------- | ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `mesh.plate.nz`, `mesh.bullet.ntheta`, `mesh.bullet.nr`, `mesh.bullet.nz_cyl`, `mesh.bullet.nz_nose` | `4`, `12`, `3`, `5`, `8` | Positive integer meshing counts, with `ntheta>=6` and `nz_nose>=2`. The plate layers are uniform through the thickness; the refinement sizes act in-plane. The nose node levels include the shoulder: cone and truncated noses have `nz_nose-1` layers, and untruncated hemispheres have `nz_nose` layers ending at the apex. |
| `mesh.plate.h_outer_factor`                                                                          | `5`                      | Far-field size divided by the plate thickness.                                                                                                                                                                                                                                                                                |
| `mesh.plate.optimize_2d`                                                                             | `true`                   | Optimize the generated target surface mesh.                                                                                                                                                                                                                                                                                   |
| `mesh.bullet.core_fraction`                                                                          | `0.4`                    | Size of the structured projectile core divided by the projectile radius; strictly between zero and one.                                                                                                                                                                                                                       |
| `mesh.refinement.zones`                                                                              | `null`                   | `null` inherits each projectile's refinement. Otherwise a nonempty list that refines the target only ([schema](#several-projectiles)).                                                                                                                                                                                        |
| `mesh.refinement.ring_radius_factor`, `mesh.refinement.ring_h_factor`                                | `1.25`, `1.5`            | Radius and size of the transition ring, divided by the radius and size of the local refinement zone. Both are positive; for an assembly the radius factor must exceed one.                                                                                                                                                    |
| `mesh.assembly.nz_flange`                                                                            | `2`                      | Layers through each flange.                                                                                                                                                                                                                                                                                                   |
| `mesh.assembly.nz_shaft`                                                                             | `3`                      | Layers along each shaft.                                                                                                                                                                                                                                                                                                      |
| `mesh.assembly.nz_pair_clearance`                                                                    | `1`                      | `four_flange`: layers per exposed end-pair shaft segment (the full pair gap under `end_faces`). The profile defaults are in the [assembly table](#assembly-dimensions).                                                                                                                                                       |
| `mesh.assembly.n_shaft`                                                                              | `10`                     | Shaft diameter divided by the local target element size.                                                                                                                                                                                                                                                                      |
| `mesh.assembly.n_flange`                                                                             | `10`                     | Twice the radial flange width divided by the local target size.                                                                                                                                                                                                                                                               |

### `materials`

The `materials` section selects one card for the target and one for the
projectile.

| Parameter                        | Default        | Meaning                                                                                                                                                           |
| -------------------------------- | -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `materials.plate`                | `"AL2024-T3"`  | Key of the plate card in the `plates` group of materials.json. `null` selects `AL2024-T3`, or `TAYLOR_PLATE` in Taylor mode.                                      |
| `materials.bullet`               | `"WELDOX460E"` | Key of the projectile card in the `bullets` group of materials.json. `null` follows `geometry.bullet.preset`: `B32APICORE` for `b32core`, otherwise `WELDOX460E`. |
| `materials.bullet_density_scale` | `1.0`          | Multiplies the projectile density before the mass and the wave speed are computed, so the viscosity, the contact scales and the step bounds change with it.       |

#### Material-card catalogue

The full constants and their sources are in
[materials.json](../../imppy/materials.json). The table summarizes the shipped cards.
Its damage-model column uses four labels:

- **Complete**: the card has a damage-initiation set and a fracture-energy
  record.
- **Complete (proxy G_f)**: a complete damage model whose evolution energy is
  declared `derived-proxy`. The label applies to that energy only; strength
  and initiation have their own source records. The card gives each source
  and the derivation of the energy.
- **Incomplete**: the card has the initiation set only. It is rejected on a
  deformable body whose damage model is enabled.
- **None declared**: the card declares no fracture model and stays plastic
  under damage.

| Key                    | Material                                     | Group  | Damage model         | Thermal data | Source / model                                                                                                             |
| ---------------------- | -------------------------------------------- | ------ | -------------------- | ------------ | -------------------------------------------------------------------------------------------------------------------------- |
| `ABQREF-AL`            | Aluminium, reference input-deck constants    | plate  | None declared        | Present      | Declared input-deck constants; see materials.json                                                                          |
| `AL2024-T3`            | Aluminium alloy                              | plate  | Complete (proxy G_f) | Present      | Lesuer (2000), FAA report DOT/FAA/AR-00/25, DOI 10.2172/11977, Tables 7-8                                                  |
| `ARMOX500T`            | Armour steel                                 | plate  | Complete (proxy G_f) | Present      | Senthil (2015), thesis Table 2.7; Iqbal et al. (2016), Int. J. Impact Eng. 96, 146–164, DOI 10.1016/j.ijimpeng.2016.05.017 |
| `ARMOX500T-ABQDECK`    | Armour steel, reference input-deck constants | plate  | Complete (proxy G_f) | Present      | Declared input-deck constants; see materials.json                                                                          |
| `TAYLOR_PLATE`         | Elastic anvil surrogate                      | plate  | None declared        | Present      | Elastic anvil for the prescribed rigid-wall boundary                                                                       |
| `B32APICORE`           | Hardened steel core                          | bullet | None declared        | Present      | Kilic et al. (2014), Mater. Des. 63, 427–438, Table 2, DOI 10.1016/j.matdes.2014.06.030                                    |
| `B32APICORE-MELTPROXY` | Hardened steel core; melt proxy              | bullet | Complete (proxy G_f) | Present      | Strength/thermal data: B32APICORE. Fracture: derived melt proxy; see materials.json.                                       |
| `APM2CORE`             | Hardened steel core                          | bullet | None declared        | Present      | Borvik, Dey and Clausen (2009), Int. J. Impact Eng. 36, 948–964, Tables 8/10, DOI 10.1016/j.ijimpeng.2008.12.003           |
| `WELDOX460E`           | Structural steel                             | bullet | Incomplete           | Present      | Borvik et al. (1999), Int. J. Impact Eng. 22(9-10) 855-886, DOI 10.1016/S0734-743X(99)00011-1                              |

#### Add or select a material card

The CLI reads `imppy/materials.json` from this checkout; there is no
per-case catalogue path. To add a material, create a new named entry under
`plates` or `bullets`, then select its name in the standard input. Use a
separate checkout when cases need different definitions of the same card.

A card is built from these blocks:

| Card block         | Required declarations and units                                                                                                                                                                                                                                                                                                                                                                 |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Base material      | Nonempty `source`; finite `E>0` [Pa], `rho>0` [kg/m³] and `-1<nu<0.5`.                                                                                                                                                                                                                                                                                                                          |
| `jc_strength`      | `A>=0`, `B>=0` [Pa], `n>0`, `C>=0`, `m>=0`, `epsdot0>0` [s⁻¹], and `rate_law="johnson-cook-1983-clamped"`. Keep the complete fitted parameter set together with its rate and temperature convention.                                                                                                                                                                                            |
| `thermal`          | Finite `Tmelt>Troom` [K], and a positive `Cp` [J/(kg·K)] when heating is selected. Level 2 also requires a nonnegative `alpha` [K⁻¹]. A selected card that carries `alpha` needs `alpha_source` and `alpha_status` (`cited-calibration` or `declared-proxy`), even with heating off. Cards used without heating keep these thermal declarations too.                                            |
| Fracture disabled  | `jc_damage=null` and a nonempty `no_fracture_model` declaration, with no `damage_evolution` block.                                                                                                                                                                                                                                                                                              |
| `jc_damage`        | `D1`–`D5`, a positive `epsdot0` [s⁻¹], and nonempty `source` and `domain`. `convention` is explicitly `johnson-cook-1985` or `abaqus`; the sign of D3 is converted from that declaration, never inferred. `rate_law` is `johnson-cook-1985-clamped`, `johnson-cook-1985-raw` or `borvik-2001-power`, matching the identified parameters. `domain` is recorded text; no run-time check reads it. |
| `damage_evolution` | For an enabled damage model: `law="exponential-energy"`, finite `G_f>0` [J/m²], `status` (`cited-calibration` or `derived-proxy`), a nonempty `source`, and optionally a nonempty `applicability`. An initiation set alone does not define softening.                                                                                                                                           |
| Strain scope       | `eqp_calibration_max` is a positive fitted strain limit or `"unknown"`, with `eqp_calibration_source`. It reports coverage and does not cap the flow curve. `eqp_hardening_cap` is separate: it changes the hardening and may be null. A fallback from that cap is not a measured calibration range.                                                                                            |

Unknown non-comment keys are rejected; metadata prefixed with an underscore
is allowed. Check the card's stress and strain, rate, temperature and damage
conventions against its cited source.

### `contact`

Contact uses a normal penalty spring, optional approach damping and Coulomb
friction. It is nodal: the boundary nodes of one body are tested against the
boundary faces of the other. Your first choice is which body supplies the
nodes:

| `contact.role`               | Constrained nodes (slave) | Opposing faces (master)  |
| ---------------------------- | ------------------------- | ------------------------ |
| `"bullet_slave"` or `"auto"` | Projectile boundary       | Selected target boundary |
| `"plate_slave"`              | Selected target boundary  | Projectile boundary      |

Both directions are available in serial and under native MPI; `"both"` is
rejected. The role selects the spatial sampling, not MPI ownership.

A penalty permits a finite overlap, so switching roles can change the
discrete response. Use `plate_slave` when the penetration of target nodes is
the quantity to resolve, such as a thin target edge against a coarser
projectile surface. Neither role is guaranteed to detect a face or edge
crossing in which no node enters the other body
([model boundaries](theory.md#model-boundaries)).

#### Contact controls

| Parameter                            | Default          | Meaning                                                                                                                                                                                                                                                                                                              |
| ------------------------------------ | ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `contact.role`                       | `"bullet_slave"` | Sampling direction, as in the table above.                                                                                                                                                                                                                                                                           |
| `contact.kn_beta`                    | `1.0`            | Finite positive multiplier $`\beta`$ of the element-derived stiffness $`K_n`$. The resulting $`K_n`$ is frozen while the spring is loaded. It is in N/m, not a stiffness per unit area. See [Choose the penalty multiplier](#choose-the-penalty-multiplier).                                                         |
| `contact.damping_ratio`              | `0.0`            | Approach-damping parameter $`\zeta\in[0,1]`$. The coefficient is $`c_n=\tau_n K_n`$, with $`\tau_n=2\zeta\ell_s/c_s`$ taken from the reference surface layer of the constrained node and the P-wave speed of its body. It is not, in general, the modal damping ratio of a pair ([law](theory.md#approach-damping)). |
| `contact.friction.mu`                | `0.3`            | Coulomb coefficient $`\mu_f`$, nonnegative and finite. Taylor mode forces it to 0.05.                                                                                                                                                                                                                                |
| `contact.friction.penalty_factor`    | `0.5`            | Tangential spring ratio $`K_t/K_n\in(0,1]`$. Zero friction gives zero tangential force.                                                                                                                                                                                                                              |
| `contact.friction.use_spring_only`   | `true`           | Set the Coulomb limit to $`\mu_f f_n`$, using the normal spring only. `false` uses the spring plus the damper force, and is rejected when both friction and damping are positive. Without damping the two limits coincide.                                                                                           |
| `contact.retention_transits`         | `3.0`            | Physical-time retention $`T_r=N_r h_{\mathrm{contact}}/c_{\max}`$, where this setting is $`N_r`$ and $`c_{\max}`$ is `c_wave`. A separate two-step jitter allowance remains even at zero, so a zero setting removes only the physical-time duration.                                                                 |
| `contact.search.surf_all`            | `true`           | Selects the initial target boundary. `true` uses its full exterior; `false` uses its faces at reference z=0, within the mesh tolerance. These faces supply the masters under `bullet_slave` and the slave nodes under `plate_slave`. Assemblies require `true`.                                                      |
| `contact.search.dip_factor_fwd`      | `2.0`            | Nonnegative factor of the forward search envelope. It does not change the [face-selection rule](#search-extent-and-cost).                                                                                                                                                                                            |
| `contact.search.rev_topk`            | `8`              | Number of centroid seeds in the reverse search. Bounds complete the candidate set, so this count never caps the candidates; `<=0` searches every active valid face.                                                                                                                                                  |
| `contact.search.quad_degeneracy_eps` | `1e-6`           | Positive relative face-area threshold $`\varepsilon`$. It changes geometric eligibility and routes near-degenerate quads to the per-pair fallback projection; the face-validity checks follow.                                                                                                                       |

**Face validity.** With longest face edge $`\ell`$, a quad is valid when
there is a unit direction along which the projections of all four
bilinear-map corner normals exceed $`\varepsilon\ell^2`$. Those normals use
the reference coordinates $`[-1,1]^2`$, so each is one quarter of the cross
product of its adjacent edges. A triangle requires
$`2A\gt 4\varepsilon\ell^2`$, where $`A`$ is its area. The checks include
rounding reserves. A valid face does not guarantee that the closest-point
search converges
([search limits](theory.md#search-and-exposed-boundary-continuation)).

**Retention.** Retention decides whether a later evaluation starts a new
contact period. Separation can close a spring and clear its storage before
retention expires; reopening within retention adds no new-period onset
sample. Retention does not authorize unresolved loaded geometry, and a change
of the selected facet does not reset a loaded spring. Removal changes the
support, and can transfer or close that spring through the
[removal work account](theory.md#damage-and-material-removal).

#### Search extent and cost

`plate_slave` searches the target nodes near the projectile. Nodes that have
contact history are always searched. Nodes without history are first screened
by distance:

- Under MPI, each worker's projectile-face box is expanded by
  $`\sqrt2\,h_\mathrm{contact}`$ per coordinate, plus a rounding-error bound.
- In serial, the box of the active faces is expanded by
  $`2h_\mathrm{contact}`$.

At the evaluated configuration, screening retains nodes eligible to start
contact under the law's birth criterion: a new contact
needs a depth $`\le h_\mathrm{contact}`$ and a tangential offset $`\le`$
depth, hence a distance $`\le\sqrt2\,h_\mathrm{contact}`$. The rejections
this search can meet on projectile faces are listed with the
[conditions that stop a run](output.md#conditions-that-stop-a-run).

Among the candidates, selection minimizes the computed distance. A previous
face is kept only when its computed distance ties the minimum exactly. A
nearer excluded face can still block a loaded pair, and selecting a farther
valid face is not sufficient to continue. Ordinary candidate projections can
use their best point without a closest-point guarantee
([search limits](theory.md#search-and-exposed-boundary-continuation)).

#### Choose the penalty multiplier

`kn_beta` multiplies a stiffness derived from the mesh and the material, so
the same number does not impose the same penetration on a different mesh or
material. To choose it:

1. State the penetration or response requirement that the case must meet.
2. Compare increasing multipliers with every other control fixed.
3. For each one, inspect the raw penetration relative to `h_contact`, the
   first-contact onset depth, the impulse, the response histories, the spring
   storage and the step count
   ([contact measurements](output.md#contact-measurements-and-thresholds)).
4. Assess the sensitivity to the step size and to the mesh separately.

A stiffer penalty can shorten the stable step, and more damping is not a
substitute for choosing the penalty. The reporting thresholds do not tune
$`K_n`$, do not change the contact law and do not enforce a penetration
limit.

### `erosion`

The `erosion` section configures removal, the rules that delete cells.
Deletion by damage is the material model at work. The collapse, geometric and
fold rules are numerical removal criteria: they can delete material whose
damage has not failed. The `removal` record of `run_status.json` counts them
apart from damage-driven deletion, and `model_scope` adds
[`NUMERICAL_REMOVAL_CONFIGURED`](output.md#model-scope).

| Parameter                                     | Default    | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| --------------------------------------------- | ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `erosion.element_deletion.enable`             | `true`     | Delete cells from constitutive damage at the accepted state. Requires `model.damage.enable` ([damage and removal](theory.md#damage-and-material-removal)).                                                                                                                                                                                                                                                                                                                                                             |
| `erosion.element_deletion.min_failed_points`  | `1`        | Number of failed material points that deletes a cell: a positive integer, or "all" to require every point. An integer above the point count of a damage-eligible cell is rejected, not clipped.                                                                                                                                                                                                                                                                                                                        |
| `erosion.collapse_deletion.enable`            | `true`     | Select the cells in which a material point's determinant or minimum singular value violates `j_gp_abort` or `sigma_gp_abort`, and delete them when the step is accepted. The whole-cell check runs first and can stop the run before this selection ([conditions that stop a run](output.md#conditions-that-stop-a-run)). With this option off, a collapsed material point stops the run.                                                                                                                              |
| `erosion.collapse_deletion.bodies`            | `"both"`   | Bodies that `erosion.collapse_deletion.enable` acts on: `both`, `plate` or `bullet`. A collapsed GP in an unselected body still stops the run.                                                                                                                                                                                                                                                                                                                                                                         |
| `erosion.geometric.enable`                    | `true`     | Whole-cell removal by a volume threshold, on the selected material classes and independent of DC. A cell with a point whose volume ratio is confirmed below `erosion.geometric.j_min` is selected for removal before the material update. An undecided cell is retained only if it passes the whole-cell check, and nonfinite or unresolved selected material stops the run. Plate removal requires damage enabled and a complete plate fracture card; projectile removal requires a deformable non-Taylor projectile. |
| `erosion.geometric.bodies`                    | `"plate"`  | Material classes subject to `erosion.geometric.j_min`: `plate`, `bullet` or `both`. Selecting the projectile disables the [projectile-fold rule](#projectile-fold-rule).                                                                                                                                                                                                                                                                                                                                               |
| `erosion.geometric.j_min`                     | `0.05`     | Removal threshold on the pointwise `det(J_current)/det(J_reference)`, strictly between zero and one. With geometric removal enabled it must exceed `limits.abort.cell_jacobian_min`.                                                                                                                                                                                                                                                                                                                                   |
| `erosion.geometric.erode_folded_bullet_cells` | `null`     | `null` applies the [projectile-fold rule](#projectile-fold-rule) where its conditions hold. An explicit value must agree with those conditions.                                                                                                                                                                                                                                                                                                                                                                        |
| `erosion.orphan_node_treatment`               | `"retain"` | `retain` keeps the last positive numerical inertia of deleted elements and lets orphan nodes coast. `freeze` sets mass, inverse mass and velocity to zero, only at nodes whose assembled surviving (physical) mass is zero; the removed kinetic energy and momentum are recorded before freezing.                                                                                                                                                                                                                      |

#### Projectile-fold rule

A projectile cell _folds_ when deformation makes its local volume ratio zero
or negative. That is a geometric failure, independent of material damage.
The projectile-fold rule handles such cells, and only when all three
conditions hold:

- `erosion.geometric.enable=true` with `erosion.geometric.bodies="plate"`;
- a deformable projectile, not Taylor mode;
- distortion control off, or active with `distortion.dc_bodies="both"`.

`erosion.geometric.erode_folded_bullet_cells` switches the rule:

| `erode_folded_bullet_cells` | Meaning                                                             |
| --------------------------- | ------------------------------------------------------------------- |
| `null` (default)            | Applies the rule when the conditions hold; otherwise leaves it off. |
| `true`                      | Applies the same rule; rejected outside those conditions.           |
| `false`                     | Rejected when those conditions hold; elsewhere the rule stays off.  |

When the rule is active, it classifies the projectile cells that fail the
whole-cell check:

- A cell is selected for removal only if an exact geometric calculation
  confirms a nonpositive local volume ratio. The target's
  `erosion.geometric.j_min` does not apply to the projectile.
- A cell whose failure stays unconfirmed or undecided is retained, without
  passing the whole-cell check, and reported in `stability_reasons`
  ([assessments at completion](output.md#assessments-at-completion)).

Outside this rule, retained cells must pass the ordinary whole-cell check.
The material-point collapse checks and the other configured removal rules
still apply. To remove projectile cells by threshold instead, enable
geometric removal with `erosion.geometric.bodies="bullet"` or `"both"`, and
leave `erode_folded_bullet_cells=null`.

The run files record the rule. `run_setup.json` holds the input value and the
resolved rule. `run_status.json` holds the
[`whole_cell_check` counts](output.md#projectile-fold-check-counts)
`failed_evaluations`, `folds_not_confirmed` and `not_passed_retained`, which
count cell evaluations, not distinct cells. A cell whose check stays
undecided gets no exact fold test and is counted in `not_passed_retained`
instead, so a zero `folds_not_confirmed` alone does not establish validity.

### `limits`

The `limits` section holds thresholds with three separate roles: _floors_
keep the arithmetic defined, _abort_ limits stop the run or select cells for
removal, and _report_ thresholds only label the result.

| Parameter                                 | Default | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                         |
| ----------------------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `limits.floors.j_min`                     | `1e-06` | Dimensionless floor for the constitutive volume weights and the mean-volume calculations. It is also the local deformation admissibility floor in the multiplicative update.                                                                                                                                                                                                                                                    |
| `limits.floors.j_inv_min`                 | `0.01`  | Dimensionless floor on `abs(det(F))` in the regularized inverse, which is used only for the viscosity rates and their step bounds. It does not replace the collapse or whole-cell checks.                                                                                                                                                                                                                                       |
| `limits.floors.j_comp_min`                | `0.3`   | Volumetric continuation threshold $`J_c`$. Below $`J_c`$ the hyperelastic model continues its potential, while the hypoelastic model bounds the mean stress from below by $`K\log(J_c)/J_c`$. With thermal expansion both use $`\bar J/\bar H`$, and the hypoelastic model stops at that stress limit ([pressure laws](theory.md#strength-return-and-pressure)).                                                                |
| `limits.abort.j_gp_abort`                 | `0.05`  | Limit on det(F) at a Gauss point. Where collapse deletion is enabled it selects the affected cells; otherwise the run stops at that step. The full inequality is in [cross-parameter checks](#cross-parameter-checks).                                                                                                                                                                                                          |
| `limits.abort.sigma_gp_abort`             | `0.02`  | Limit on the minimum singular value at a Gauss point, handled like `j_gp_abort`.                                                                                                                                                                                                                                                                                                                                                |
| `limits.abort.j_abort_min`                | `1e-10` | Dimensionless limit in (0, 1] on the [quadrature-based element mean](theory.md#element-geometry-measures), distinct from the point and whole-cell minima. A failure stops the CLI; a restoring library call restores its accepted state.                                                                                                                                                                                        |
| `limits.abort.cell_jacobian_min`          | `1e-08` | Minimum pointwise ratio det(J_current)/det(J_reference) that the whole-cell check requires at the end of the trial, in (0,1]. The sign of the reference map is guaranteed at startup.                                                                                                                                                                                                                                           |
| `limits.abort.cell_jacobian_max_depth`    | `6`     | Integer in [0, 8]: the maximum subdivision depth for cells that the whole-cell check cannot yet decide. Each cell ends passed, violating or undecided. A retained cell must pass, except under the [projectile-fold rule](#projectile-fold-rule). Nonfinite or unclassifiable geometry stops the run.                                                                                                                           |
| `limits.report.validity_j_min`            | `0.85`  | Advisory observation level for det(F) at a Gauss point. Set it from the compression range over which the card's constant bulk modulus is acceptable. A crossing is recorded in `run_status.model_validity` and does not abort the run; this is not the inversion threshold.                                                                                                                                                     |
| `limits.report.validity_sigma_min`        | `0.5`   | Advisory observation level for the minimum stretch, reported like `validity_j_min` ([model validity](output.md#model-validity-boundary)).                                                                                                                                                                                                                                                                                       |
| `limits.report.energy_closure_tol`        | `0.015` | Fractional assessment threshold in (0,1], relative to the positive initial kinetic energy. It applies to the sampled `accounted_energy_with_contact_storage` drift and to the work-residual maximum at completed endpoints; `run_status.json.energy` flags each exceedance separately. It also scales the rigid-projection dissipation assessment. A zero or nonfinite reference, or incomplete endpoint coverage, cannot pass. |
| `limits.report.pen_target_fraction`       | `0.1`   | Depth threshold for a fresh contact onset, in (0,1), relative to h_contact. It drives the `CONTACT_ONSET_DEPTH_EXCEEDED` reporting flag and the penetration-warning counts. The separate run-wide CONTACT_PENETRATION_TARGET_EXCEEDED threshold is 1.0h. Neither sets the penalty stiffness.                                                                                                                                    |
| `limits.report.stability_cfl_max`         | `0.9`   | **Reference only.** Reporting limit for `time.cfl_safety`, in (0,1]. Exceeding it adds the stability reason TIME_STEP_STABILITY_LIMIT_EXCEEDED (status `COMPLETED_CHECKS_NOT_PASSED`) and leaves step selection unchanged. It is a chosen threshold, not the stability limit of one.                                                                                                                                            |
| `limits.report.stability_contact_cfl_max` | `0.5`   | **Reference only.** Assessment threshold in (0,1] for the measured ratio of the accepted interval to the contact-only critical step ([`time`](#time)); it is not a derived stability limit. Exceeding it adds the CONTACT_STEP_RESOLUTION_FLAG_EXCEEDED reporting flag and changes neither step selection nor the completion status.                                                                                            |

One terminal check has no configurable threshold. `run_status.json.momentum`
checks the accepted half-step impulse balance using the numerical lumped
inertia, against a computed round-off allowance. See the
[momentum fields and balance](output.md#momentum-balance); when the accepted
state is unavailable, the balance is explicitly reported as unmeasured.

### `distortion`

The `distortion` section configures distortion control (DC), which corrects
velocities or adds forces to resist cell collapse
([theory](theory.md#distortion-control)). It is off by default.

| Parameter                        | Default               | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| -------------------------------- | --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `distortion.dc_mode`             | `"off"`               | "off", "impulse" (mass-metric velocity projection) or "force". The numeric strings "1" and "0" mean force and off; "1" does not select impulse. Force and off need `distortion.dc_cell=false`, as selected in the templates.                                                                                                                                                                                                                                                                                                                                  |
| `distortion.dc_bodies`           | `"both"`              | Material classes that the enabled DC mechanism applies to: `both`, `plate` or `bullet`. The selection covers the GP, corner and whole-cell rows and the force and corner-force terms. A rigid projectile stays excluded, and all instances of a class share the selection.                                                                                                                                                                                                                                                                                    |
| `distortion.dc_cell`             | `false`               | Extend the impulse correction to whole-cell geometry. A cell whose map would fail the whole-cell check receives adaptive constraints, for up to `solvers.dc.cell_max_passes` passes; the run stops if no admissible correction is found. Requires `dc_mode="impulse"`. It enables no damage and no deletion. The signed correction work is recorded in `distortion_control_work`. A kinetic-energy gain adds `DC_IMPULSE_KE_INJECTION` when a non-restoring application produces it, or when the accumulated gain exceeds 10⁻⁶ of the initial kinetic energy. |
| `distortion.dc_r`                | `0.1`                 | Asymptote of the force barrier, and stretch threshold of the impulse correction ([distinct roles](theory.md#distortion-control)). Finite, nonnegative and below dc_r_act. Stretch rows that are already below the threshold arrest compression; they do not restore the stretch. With corner force enabled it must be positive, and it sets the activation distance and span: dc_r times the cell's minimum distance between distinct reference vertices.                                                                                                     |
| `distortion.dc_r_act`            | `0.2`                 | Activation level of the GP barrier and initial screen of the impulse rows, with dc_r < dc_r_act <= 1. No barrier acts at a point whose smallest stretch is at least this value. The whole-cell check can reject the drift before the sampled stretches reach it ([conditions that stop a run](output.md#conditions-that-stop-a-run)).                                                                                                                                                                                                                         |
| `distortion.dc_d_floor`          | `0.005`               | Dimensionless floor on the barrier distance, strictly between 0 and distortion.dc_r_act - dc_r.                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `distortion.impulse.corner`      | `true`                | Include corner stretch rows in impulse mode. It selects no corner-force and no force-barrier terms.                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `distortion.corner_force.enable` | `false`               | Corner-force supplement to the impulse correction. Requires `dc_mode="impulse"` and `distortion.dc_r>0`.                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `distortion.corner_force.beta`   | `0.08506944444444464` | Positive dimensionless multiplier of the corner-force budget in impulse mode. It sets the stiffness $`K_e`$ (N/m) of the [corner-force formula](theory.md#distortion-control). The default β=1/0.96²−1 represents a nominal 4% frozen-step reduction; 4β must be finite.                                                                                                                                                                                                                                                                                      |

The four `distortion.impulse.speed.*` switches change how the impulse solve
is executed and keep its acceptance checks. The
[safeguard table](#changing-safeguards-deliberately) says when each is worth
trying.

| Parameter                                             | Default | Meaning                                                                                                                                                                                                                                                      |
| ----------------------------------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `distortion.impulse.speed.fast_rows`                  | `false` | Reuse the corner SVD factors of an unchanged corner map within one native impulse application (with `distortion.dc_cell` and `distortion.impulse.corner` on). Under MPI, also fuse the rank reductions of every impulse application.                         |
| `distortion.impulse.speed.scan_prefilter`             | `false` | With `distortion.dc_cell` and `distortion.impulse.corner` on: in whole-cell rebuild scans, skip the SVD of corners that a start-of-step screen, with a stated SVD rounding bound, shows cannot produce a constraint row. Uncertain cases take the full path. |
| `distortion.impulse.speed.colour_deferred_completion` | `false` | Under MPI: fold each colour's completion agreement in an impulse sweep into the next colour's update agreement, which saves one collective per colour except the last. The accepted values are unchanged.                                                    |
| `distortion.impulse.speed.coarse_persistent_worker`   | `false` | Native kernels: keep one coarse-proposer worker per process, instead of starting one for each coarse proposal of the impulse solve. Proposals are validated as before; after a worker failure, later requests use a one-shot worker.                         |

### `regularization`

The `regularization` section configures the numerical stabilization:
artificial viscosity and hourglass control.

| Parameter                                     | Default | Meaning                                                                                                                                                                                                                                                                                                                                                                                 |
| --------------------------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `regularization.bulk_visc.enable`             | `true`  | Linear and quadratic volumetric artificial viscosity ([bulk viscosity](theory.md#bulk-viscosity)).                                                                                                                                                                                                                                                                                      |
| `regularization.bulk_visc.b1`                 | `0.06`  | Nonnegative linear bulk-viscosity coefficient, active in compression and expansion.                                                                                                                                                                                                                                                                                                     |
| `regularization.bulk_visc.b2`                 | `1.2`   | Nonnegative coefficient whose square multiplies the quadratic term, which acts in compression only.                                                                                                                                                                                                                                                                                     |
| `regularization.strain_rate_viscosity.enable` | `false` | Mesh-scaled strain-rate viscosity, an alternative to bulk viscosity that damps compression and deviatoric flow, uniform shear included ([stress law](theory.md#strain-rate-viscosity)). Requires `regularization.bulk_visc.enable=false` and `model.irs_order=1` or `2`. Its cumulative dissipated work is reported in `strain_rate_viscosity_work_share`, a share of `numerical_work`. |
| `regularization.strain_rate_viscosity.c1`     | `0.3`   | Nonnegative dimensionless compression coefficient; active only with strain-rate viscosity enabled.                                                                                                                                                                                                                                                                                      |
| `regularization.strain_rate_viscosity.c2`     | `0.8`   | Nonnegative dimensionless deviatoric coefficient; active only with strain-rate viscosity enabled.                                                                                                                                                                                                                                                                                       |
| `regularization.hourglass_control`            | `"off"` | Hourglass law for one-point HEX8 and WEDGE6 cells: off, viscous, physical or material. Any value other than off requires `model.irs_order=0`. Under physical and material, wedges use viscous stabilization. See [hourglass stabilization](theory.md#hourglass-stabilization) and the one-point row of the [conditions that stop a run](output.md#conditions-that-stop-a-run).          |

Material hourglass is restricted to hypo/GN with thermal coupling off. With
it, the failed-point count (`erosion.element_deletion.min_failed_points`)
accepts `"all"` or `1`.

### `output`

The `output` section selects what a run writes, and how often. The
[output guide](output.md) describes the files.

| Parameter                                                                | Default                    | Meaning                                                                                                                                                                                                                                                                                                                                    |
| ------------------------------------------------------------------------ | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `output.console`                                                         | `"standard"`               | `"standard"` selects the [13-column monitor](output.md#impact_monitortxt). `"full"` keeps the expanded monitor, prints detailed console output and the final status JSON, and writes `effective_config.json` and `energy_channels.txt`. Both keep `run_setup.json` and `history.jsonl`, and the numerical checks are the same.             |
| `output.archive_sources`                                                 | `true`                     | Save package sources, data and notices in the [run directory](output.md#run-files). `false` skips this archive only.                                                                                                                                                                                                                       |
| `output.mon_every`                                                       | `50`                       | Interval between monitor rows, in accepted steps. The available validity criteria and the closed-work checks operate independently of this cadence.                                                                                                                                                                                        |
| `output.vtk.enable`                                                      | `true`                     | Write the temporal `impact.vtkhdf` visualization file. `false` skips visualization sampling and projection.                                                                                                                                                                                                                                |
| `output.vtk.asynchronous`                                                | `false`                    | Rank 0 writes each VTKHDF step on its I/O thread. Sampling and MPI stay on the main thread, and the next frame or the final drain waits for the queued step.                                                                                                                                                                               |
| `output.vtk.gzip`                                                        | `4`                        | Deflate level per field and step, 0..9 (0 = uncompressed). The values stay exact.                                                                                                                                                                                                                                                          |
| `output.probe.x0`, `output.probe.y0`, `output.probe.r`, `output.probe.z` | `0`, `0`, `0.005`, `0.001` | Centre, radius and depth of the plate reference probe, in metres and in absolute coordinates. The point probe is at z=0; PEEQ uses the reference cylinder with `0<z<output.probe.z`. The probe requires `0<output.probe.z<=geometry.plate.thickness` and a cylinder inside the plate. These coordinates do not follow the impact position. |
| `output.plastic_cells`                                                   | `false`                    | Write `plastic_cells_rank<R>.npz` at termination. For each local cell it holds the committed plastic work, the activity, the body class, the Gmsh material-region tag and the reference vertices. The material-hourglass `material_hg_work_corr` work is reported separately.                                                              |

### `execution`

The `execution` section selects the kernels, the thread count and the
garbage-collection (GC) policy.

| Parameter                     | Default                                               | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| ----------------------------- | ----------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `execution.use_cpp`           | `false` in serial; `true` under MPI when omitted/null | An explicit `false` selects the serial Python implementations and is rejected under MPI. `true` selects all three native kernel bundles. An input that needs a missing module is rejected, and a stale build stops the run at solver setup ([run status](output.md#run-status)).                                                                                                                                                         |
| `execution.threads`           | `4`                                                   | Serial OpenMP thread count. Serial startup requires at least this many allowed CPUs, with Python kernels too. Under MPI it is forced to one per rank before the CPU-affinity check.                                                                                                                                                                                                                                                      |
| `execution.omp_wait_policy`   | `"auto"`                                              | OpenMP wait policy; it controls only how idle threads use the CPU. `auto` selects passive waiting under MPI and inherits the runtime policy in serial; `active`, `passive` and `inherit` are explicit. An exported `OMP_WAIT_POLICY=ACTIVE/PASSIVE` overrides the field and is recorded in the configuration of `run_setup.json` as `active` or `passive`; `auto` is recorded as `auto`. An explicit `GOMP_SPINCOUNT` is left unchanged. |
| `execution.gc.mode`           | `"freeze"`                                            | Cyclic collection during stepping. `freeze` collects and freezes after setup, then unfreezes at exit. `none` keeps the Python defaults. `freeze_periodic` also collects every `execution.gc.refreeze_steps`; the ranks agree on any failure at those events before stepping continues.                                                                                                                                                   |
| `execution.gc.refreeze_steps` | `null`                                                | Positive integer interval, required only for `freeze_periodic`; `null` under the other modes. Choose it from the peak memory per rank of short runs (scheduler accounting) and the available memory.                                                                                                                                                                                                                                     |

### `parallel`

The `parallel` section configures MPI execution: the contact exchange, core
lending and the mesh partition. The
[MPI guide](../installation.md#mpi-execution) covers the launch.

| Parameter                                  | Default     | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ------------------------------------------ | ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `parallel.use_mpi`                         | `false`     | Native distributed mesh, fields and contact. Requires mpi4py and the three native modules, and at least three ranks: one empty coordinator and at least two workers. Smaller counts are rejected ([run status](output.md#run-status)), and so is an explicit `execution.use_cpp=false` or `IMPY_USE_CPP=0`.                                                                                                                                                                                                                                                                   |
| `parallel.contact.query_batch`             | `1024`      | Positive maximum number of slave points in one peer-search message. It controls transport memory and latency only.                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `parallel.contact.max_concurrent_messages` | `8`         | Positive size of the peer-search window. A smaller window limits the concurrent peer packets and the transient memory, but requires more exchange phases.                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `parallel.contact.balance_interval`        | `1`         | Cadence of the work-balancing check, in completed contact calls; zero keeps fixed owners. Migration changes the work distribution and the summation grouping, so measure its cost for the intended case.                                                                                                                                                                                                                                                                                                                                                                      |
| `parallel.contact.reply_threads`           | `1`         | Positive size of each rank's native nodal contact reply team under MPI; inactive in serial. On every platform, ordinary teams must fit all node-local ranks' available CPU capacity. An explicit idle-core pool is optional. Core lending is also available ([reply teams](#reply-teams-and-core-lending)).                                                                                                                                                                                                                                                                   |
| `parallel.lending.contact`                 | `"off"`     | `off` or `lend`. With `lend`, under MPI, waiting ranks lend their logical CPUs to another rank's reply team ([requirements](#reply-teams-and-core-lending)). Inactive in serial.                                                                                                                                                                                                                                                                                                                                                                                              |
| `parallel.lending.constitutive`            | `"off"`     | off or lend. Under MPI, eligible fused hypoelastic updates borrow the CPUs of waiting ranks through the node lending window; other calls use their serial kernel path. Requires `parallel.use_mpi=true` and `parallel.lending.contact="lend"`.                                                                                                                                                                                                                                                                                                                                |
| `parallel.lending.min_request_bytes`       | `0`         | A contact window lends only when some rank receives at least this many request bytes. Zero means unset, and is rejected with `parallel.lending.contact=lend`. Smaller values lend in more windows; compare the loop time of short runs ([estimate the cost](#execution-and-cost)).                                                                                                                                                                                                                                                                                            |
| `parallel.partition.method`                | `"dolfinx"` | Startup graph partitioner. `dolfinx` uses the default. `gp` requires MPI and uses material-point counts as relative work costs; IRS0 uses the IRS1 cost counts without changing its mechanical integration rule.                                                                                                                                                                                                                                                                                                                                                              |
| `parallel.partition.gp.edges`              | `"unit"`    | Edge weights of the dual graph: `unit` or `shared_vertices` (shared vertices approximate the interface cost). Non-default edges require `parallel.partition.method="gp"`.                                                                                                                                                                                                                                                                                                                                                                                                     |
| `parallel.partition.gp.focus_radius`       | `0.0`       | Radius in metres around each impact centre; the target cells inside it receive `parallel.partition.gp.focus_weight`. Zero disables it.                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `parallel.partition.gp.focus_weight`       | `1.0`       | GP partition cost factor, at least one, for the plate cells inside the focus radius. A value above one requires GP partitioning and a positive focus radius.                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `parallel.partition.gp.bullet_weight`      | `1.0`       | GP partition cost factor, at least one, for projectile cells. A value above one requires GP partitioning.                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `parallel.partition.gp.bullet_front`       | `0.0`       | Distance in metres behind the tip, along the impact axis, to which the projectile weighting is restricted. Zero weights the whole projectile; a positive value requires `parallel.partition.gp.bullet_weight>1`.                                                                                                                                                                                                                                                                                                                                                              |
| `parallel.partition.gp.classes`            | `""`        | Optional GP balance constraints: comma-separated distinct names among `projectile`, `contact_faces` and `impact_zone` (target cells within `parallel.partition.gp.focus_radius` of an impact centre). Requires `parallel.partition.method="gp"` and both cost factors equal to one; empty uses one work constraint. A sparse or unavailable class is dropped with a `[partition gp] class <name> is not balanced: <reason>` console line, and so is `impact_zone` with a zero radius (reason `parallel.partition.gp.focus_radius is zero`). The imbalance limits are targets. |

#### Reply teams and core lending

Ordinary reply teams have no fixed numerical ceiling: every rank's complete
team must fit its allowed CPUs concurrently with the other node-local teams.
An explicit idle-core pool is optional.

Useful team size depends on the number and cost of contact queries, their
distribution among ranks and the available CPUs. Extra threads add
synchronization and coordination; they can slow a small contact patch.
Constitutive lending also depends on local material-point workload. Compare
short runs with identical physical inputs and different team sizes.

**Core lending** (`parallel.lending.contact="lend"`) lets waiting ranks lend
their CPUs. Startup requires all of the following:

- `parallel.contact.reply_threads` from 2 to 256, the shared protocol's participant capacity;
- a positive `parallel.lending.min_request_bytes`;
- one distinct logical CPU (hardware thread) per rank
  ([MPI launch](../installation.md#mpi-execution));
- at most 256 ranks per node;
- `IMPY_CONTACT_REPLY_POOL` unset;
- a wait policy that resolves to passive after any exported
  `OMP_WAIT_POLICY`. The default `execution.omp_wait_policy="auto"` gives
  that under MPI; a resolved `active` or `inherit` is refused;
- `GOMP_SPINCOUNT` unset or `0`.

Rank 0 prints the admitted team on a `[contact-lend]` line at startup.

**An optional idle-core pool** (`IMPY_CONTACT_REPLY_POOL`) declares spare CPUs.
The variable lists comma-separated CPU IDs, the same on every node-local rank
and inside each rank's affinity mask; the one-CPU binding of the
[MPI guide](../installation.md#mpi-execution) cannot hold a pool. The pool must
leave each rank at least one CPU of its own, and hold at least
node_local_ranks × (`parallel.contact.reply_threads` − 1) CPUs. Rank 0 prints
the pool on a `[contact-reply]` line at startup. This checks capacity; it does
not pin threads or reserve CPUs from other applications.

### `solvers`

The `solvers` section holds the tolerances and iteration limits of the two
constraint solves: DC (distortion control) and KIN (the velocity-level
contact solve of a rigid projectile).

| Parameter                    | Default | Meaning                                                                                                                                                                                                                                                                                                                                       |
| ---------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `solvers.rtol`               | `1e-10` | Positive dimensionless relative KKT tolerance, shared by the DC and KIN solves.                                                                                                                                                                                                                                                               |
| `solvers.fe_factor`          | `8.0`   | Forward-error safety factor on the machine-epsilon estimate, in [1, inf).                                                                                                                                                                                                                                                                     |
| `solvers.dc.max_sweeps`      | `100`   | Limit on local projected sweeps per fixed constraint set, an integer in [1,10000]. Every candidate must pass the same KKT checks, and a final bounded solve failure rejects the step ([restoring library call](concepts.md#glossary)). With a limit of 1, the cold restart, the coarse recovery and the stalled whole-cell patch are omitted. |
| `solvers.dc.relaxation`      | `1.0`   | Projected SOR factor, strictly between zero and two; one gives the standard update. A nonunit factor that has not converged halfway through the sweep limit restarts with factor one. The tolerances are unchanged.                                                                                                                           |
| `solvers.dc.stretch_atol`    | `1e-12` | Positive absolute bound of DC on a singular-stretch increment.                                                                                                                                                                                                                                                                                |
| `solvers.dc.jacobian_atol`   | `1e-12` | Positive absolute bound of whole-cell DC on a determinant-ratio increment.                                                                                                                                                                                                                                                                    |
| `solvers.dc.cell_max_passes` | `16`    | Maximum number of adaptive whole-cell solve passes, an integer in [1,100]. Exhausting it rejects the step, as for `solvers.dc.max_sweeps`.                                                                                                                                                                                                    |
| `solvers.kin.max_sweeps`     | `100`   | Iteration limit of the rigid-contact solve, in [1,10000]. Exhausting it rejects the step; raising it does not loosen the KKT checks.                                                                                                                                                                                                          |
| `solvers.kin.gap_rel`        | `1e-09` | Positive dimensionless coefficient. Multiplied by the handover depth [m], it gives the KIN gap tolerance.                                                                                                                                                                                                                                     |
| `solvers.kin.i_cond_rel`     | `1e-12` | Positive dimensionless bound on the inertia conditioning, relative to its scale.                                                                                                                                                                                                                                                              |

With `distortion.dc_cell=true`, DC checks the whole-cell endpoint after it
solves its current linear rows. An unresolved endpoint can add rows and
require another solve, up to `solvers.dc.cell_max_passes`. Coarse proposals
and reduced-space recovery can accelerate a fixed-row solve, but each
candidate must pass the original feasibility, stationarity and
complementarity checks. Neither iteration limit changes the geometric
threshold or loosens those checks.

### `debug`

The `debug` section adds observations. Its fields add storage or diagnostic
work without changing the selected force, contact or material law.

| Parameter                    | Default | Meaning                                                                                                                                                                                                                                                                                                                   |
| ---------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `debug.store_strain_tensors` | `false` | Allocate elastic and plastic strain diagnostics, readable only through `ExplicitSolver.material.history.e` and `.ep`. The fields feed no force, hardening or step calculation ([strain diagnostics](#strain-diagnostics)).                                                                                                |
| `debug.contact_diagnostics`  | `false` | **Reference only.** Add contact-work truncation and closure columns and orphan-node columns to the full-mode monitor, add a `contact_diagnostics` object to each `history.jsonl` row, and write a per-rank contact event record, `contact_record_rank<R>.npz` ([run files](output.md#run-files)).                         |
| `debug.timestep_terms`       | `false` | **Reference only.** Write the [selection inputs and accepted-step annotations](output.md#per-step-timestep-trace) of each accepted step to `timestep_terms.jsonl`. The file can be large.                                                                                                                                 |
| `debug.event_timers`         | `0`     | **Reference only.** Zero disables it. A positive integer allocates that many timing-event slots per rank; the ranks agree on allocation failures before output is initialized, and later events are counted as dropped. Writes `event_timers_rank<RRR>.npz` after stepping. Scopes can overlap, and they add no barriers. |
| `debug.capture`              | `[]`    | **Reference only.** Serial contact capture requests ([Contact capture files](#contact-capture-files)).                                                                                                                                                                                                                    |
| `debug.fric_debug`           | `false` | **Reference only.** Observe the tangential work terms and slip magnitudes: active contact prints periodic `FRICDBG` summaries to stdout, outside the energy balance. Zero friction produces no sliding-work data.                                                                                                         |
| `debug.kink_diagnostic`      | `false` | **Reference only.** Compute the elastic/plastic energy-mismatch diagnostic for flowing hypo/GN and multiplicative material updates. The result accumulates in `diagnostics.kink` of every `history.jsonl` row (zero unless enabled); it is not counted as mechanical work.                                                |
| `debug.dc_debug`             | `false` | **Reference only.** Write `# DCDBG` work and row diagnostics to the monitor stream when an impulse distortion correction executes.                                                                                                                                                                                        |
| `debug.pd_probe`             | `false` | **Reference only.** Print `PDPROBE` summaries of plastic increment and yield overshoot to stdout for flowing hypoelastic points. This adds diagnostic work and can bypass the fused hypo update.                                                                                                                          |
| `debug.opposite_overlap`     | `false` | **Reference only.** Serial only: a force-free search in the unselected contact direction. A CLI run writes its counts to no file. It is not a second owning contact pass.                                                                                                                                                 |
| `debug.residue_dump_step`    | `-1`    | **Reference only.** Serial only: the contact evaluation index (not a monitor frame) to dump, or -1 to disable. The largest per-pair work residues and the aggregate counts go to `residue_dump_step<N>.txt` in the working directory of the process; repeated evaluations of that step can replace the file.              |
| `debug.contact_event_trace`  | `false` | **Reference only.** Add the accepted contact-energy event boundaries as monitor comments. VTK frames are unaffected.                                                                                                                                                                                                      |

#### Strain diagnostics

With `debug.store_strain_tensors=true`, both tensors have six dimensionless
spatial components, ordered `(xx, yy, zz, xy, yz, xz)`, with tensorial shear.

`history.e` is the deviatoric stress estimate $`s/(2\mu)`$ for `hypo`, or the
deviatoric elastic log stretch for `hyper`; it contains no volume strain.
`history.ep` accumulates the plastic flow, transported by the total-polar
increment:

```math
E^p_{n+1}=Q E^p_n Q^T+\Delta\varepsilon_p,\qquad Q=R_{n+1}R_n^T.
```

This diagnostic is neither $`\log F_p`$ nor a tensor whose norm gives the
accumulated PEEQ. Deleted or removal-selected points keep their tensor and
frame. Storing these fields adds work and bypasses the fused hypoelastic
update.

#### Contact capture files

`debug.capture` requests detailed dumps of the contact evaluation at chosen
nodes of a serial run.

- It holds unique integer `[step, node]` pairs, with `step>=1` and `node>=0`,
  and requires `debug.contact_diagnostics=true`. For example,
  `"debug": {"contact_diagnostics": true, "capture": [[12, 34]]}` requests
  node 34 at the contact evaluation steps 11 and 12.
- The node is the zero-based IMPPY physical vertex index (the serial mesh
  row), not the Gmsh node tag.
- Each request captures the evaluations at steps `step-1` and `step`,
  including consumed terminal or repeated evaluations. A capture does not
  confirm that its step was accepted.
- The dumps and their frozen inputs are written beside
  `contact_record_rank0.npz`, named by step and consumption ordinal. A
  requested step may never be reached, so a missing dump does not show that
  its contact event was absent.
- Inspect the numeric arrays with `allow_pickle=False`. Frozen snapshots
  use Python pickle, which can execute code. Only restore snapshots from a
  trusted source.

## Overrides and checks

### Environment overrides

An environment variable can override one field of the input pair for a single
launch. That is convenient for a parameter sweep or a shortened test run.

A value is resolved in this order, from the lowest precedence to the highest:

1. library defaults, with the selected presets supplying the controls you
   left unspecified ([defaults and presets](#defaults-presets-and-null));
2. the disjoint standard/advanced input pair;
3. the recognized environment overrides below;
4. forced mode values: Taylor mode sets a flat nose and friction 0.05,
   overriding `contact.friction.mu` and `IMPY_MU_FRIC`, and MPI sets one
   computational thread per rank.

The input files alone therefore do not say what ran. Inspect the `config`
entry of `run_setup.json`, which records the resolved values under internal
names.

Overrides follow four rules:

- Booleans are **`0` or `1`**; `true`, `false`, `on` and `off` are rejected.
- Numeric overrides pass the same checks as JSON values.
- An override cannot express JSON `null`. To get a field's `null` behavior,
  set the field to `null` in the input and unset its override. Unsetting an
  override otherwise leaves the input or default value in force.
- Use the spellings shown in the table, including their case.

| Environment variable                   | Configuration field                           | Value                                                                                                           |
| -------------------------------------- | --------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| `IMPY_IRS_ORDER`                       | `model.irs_order`                             | integer                                                                                                         |
| `IMPY_VOL_MODEL`                       | `model.constitutive_model`                    | `hypo` / `hyper`                                                                                                |
| `IMPY_STRESS_RATE`                     | `model.stress_rate`                           | `gn` / `jaumann`                                                                                                |
| `IMPY_CFL_SAFETY`                      | `time.cfl_safety`                             | number in (0,1)                                                                                                 |
| `IMPY_CONTACT_CFL`                     | `time.contact_cfl`                            | number in (0,1]                                                                                                 |
| `IMPY_STEP_GROWTH`                     | `time.step_growth`                            | 0 / 1                                                                                                           |
| `IMPY_TEND`                            | `time.t_end`                                  | seconds                                                                                                         |
| `IMPY_ENERGY_TOL`                      | `limits.report.energy_closure_tol`            | fraction                                                                                                        |
| `IMPY_DT_COMPOSITE`                    | `time.dt_composite.enable`                    | 0 / 1                                                                                                           |
| `IMPY_DT_WORK_RESIDUAL_LIMIT`          | `time.dt_composite.work_residual_limit`       | joules                                                                                                          |
| `IMPY_RIGID_BULLET`                    | `scenario.rigid_bullet.enable`                | 0 / 1                                                                                                           |
| `IMPY_BULLET_MASS`                     | `scenario.rigid_bullet.mass_override`         | kilograms                                                                                                       |
| `IMPY_BULLET_DENSITY_SCALE`            | `materials.bullet_density_scale`              | positive number                                                                                                 |
| `IMPY_V_BULLET`                        | `scenario.v_bullet`                           | m/s                                                                                                             |
| `IMPY_MU_FRIC`                         | `contact.friction.mu`                         | nonnegative number                                                                                              |
| `IMPY_TAYLOR`                          | `benchmark.case`                              | 0 / 1; 1 selects `taylor`                                                                                       |
| `IMPY_PLATE_T`                         | `geometry.plate.thickness`                    | metres                                                                                                          |
| `IMPY_BULLET_GEOM`                     | `geometry.bullet.preset`                      | `legacy` / `b32core`                                                                                            |
| `IMPY_BULLET_R`                        | `geometry.bullet.radius`                      | metres                                                                                                          |
| `IMPY_NOSE_LEN`                        | `geometry.bullet.nose_length`                 | metres                                                                                                          |
| `IMPY_TIP_R`                           | `geometry.bullet.tip_radius`                  | metres                                                                                                          |
| `IMPY_BULLET_LCYL`                     | `geometry.bullet.length`                      | metres                                                                                                          |
| `IMPY_TILT_DEG`                        | `geometry.impact.tilt_deg`                    | degrees                                                                                                         |
| `IMPY_NZ_PLATE`                        | `mesh.plate.nz`                               | integer                                                                                                         |
| `IMPY_NTHETA_BULLET`                   | `mesh.bullet.ntheta`                          | integer                                                                                                         |
| `IMPY_PLATE_MAT`                       | `materials.plate`                             | card name in `plates`                                                                                           |
| `IMPY_BULLET_MAT`                      | `materials.bullet`                            | card name in `bullets`                                                                                          |
| `IMPY_THERMAL`                         | `model.thermal.enable`                        | 0 / 1                                                                                                           |
| `IMPY_THERMAL_DILATATION`              | `model.thermal.dilatation`                    | 0 / 1                                                                                                           |
| `IMPY_THERMAL_BETA`                    | `model.thermal.beta`                          | fraction                                                                                                        |
| `IMPY_CONTACT_DAMPING_RATIO`           | `contact.damping_ratio`                       | number                                                                                                          |
| `IMPY_CONTACT_ROLE`                    | `contact.role`                                | `bullet_slave` / `plate_slave` / `auto`                                                                         |
| `IMPY_KIN_CONTACT`                     | `scenario.rigid_bullet.kin_contact`           | 0 / 1                                                                                                           |
| `IMPY_SURF_ALL`                        | `contact.search.surf_all`                     | 0 / 1                                                                                                           |
| `IMPY_KN_BETA`                         | `contact.kn_beta`                             | positive number                                                                                                 |
| `IMPY_DC`                              | `distortion.dc_mode`                          | `impulse` / `force` / `off` (force and off need `distortion.dc_cell=false`); aliases `1` → `force`, `0` → `off` |
| `IMPY_ERODE_FOLDED_BULLET`             | `erosion.geometric.erode_folded_bullet_cells` | 0 / 1                                                                                                           |
| `IMPY_DELETE_COLLAPSED_ELEMENTS`       | `erosion.collapse_deletion.enable`            | 0 / 1                                                                                                           |
| `IMPY_DC_CORNER`                       | `distortion.impulse.corner`                   | 0 / 1                                                                                                           |
| `IMPY_CORNER_FORCE`                    | `distortion.corner_force.enable`              | 0 / 1                                                                                                           |
| `IMPY_BULK_VISC`                       | `regularization.bulk_visc.enable`             | 0 / 1                                                                                                           |
| `IMPY_HOURGLASS`                       | `regularization.hourglass_control`            | `off` / `viscous` / `physical` / `material`                                                                     |
| `IMPY_VTK`                             | `output.vtk.enable`                           | 0 / 1                                                                                                           |
| `IMPY_ARCHIVE_SOURCES`                 | `output.archive_sources`                      | 0 / 1                                                                                                           |
| `IMPY_MON_EVERY`                       | `output.mon_every`                            | positive integer                                                                                                |
| `IMPY_THREADS`                         | `execution.threads`                           | positive integer                                                                                                |
| `IMPY_TIMESTEP_TERMS`                  | `debug.timestep_terms`                        | 0 / 1                                                                                                           |
| `IMPY_EVENT_TIMERS`                    | `debug.event_timers`                          | nonnegative slot count                                                                                          |
| `IMPY_USE_CPP`                         | `execution.use_cpp`                           | 0 / 1; MPI requires 1                                                                                           |
| `IMPY_USE_MPI`                         | `parallel.use_mpi`                            | 0 / 1                                                                                                           |
| `IMPY_CONTACT_QUERY_BATCH`             | `parallel.contact.query_batch`                | positive integer                                                                                                |
| `IMPY_CONTACT_MAX_CONCURRENT_MESSAGES` | `parallel.contact.max_concurrent_messages`    | positive integer                                                                                                |
| `IMPY_CONTACT_BALANCE_INTERVAL`        | `parallel.contact.balance_interval`           | nonnegative integer                                                                                             |
| `IMPY_CONTACT_REPLY_THREADS`           | `parallel.contact.reply_threads`              | positive integer                                                                                                |
| `IMPY_CONTACT_CORE_LENDING`            | `parallel.lending.contact`                    | `off` / `lend`                                                                                                  |
| `IMPY_CONTACT_MIN_REQUEST_BYTES`       | `parallel.lending.min_request_bytes`          | nonnegative integer                                                                                             |
| `IMPY_CONSTITUTIVE_CORE_LENDING`       | `parallel.lending.constitutive`               | `off` / `lend`                                                                                                  |
| `IMPY_PARTITION`                       | `parallel.partition.method`                   | `dolfinx` / `gp`                                                                                                |
| `IMPY_PARTITION_EDGES`                 | `parallel.partition.gp.edges`                 | `unit` / `shared_vertices`                                                                                      |
| `IMPY_PARTITION_FOCUS_RADIUS`          | `parallel.partition.gp.focus_radius`          | metres                                                                                                          |
| `IMPY_PARTITION_FOCUS_WEIGHT`          | `parallel.partition.gp.focus_weight`          | number >= 1                                                                                                     |
| `IMPY_PARTITION_BULLET_WEIGHT`         | `parallel.partition.gp.bullet_weight`         | number >= 1                                                                                                     |
| `IMPY_PARTITION_BULLET_FRONT`          | `parallel.partition.gp.bullet_front`          | metres                                                                                                          |
| `IMPY_PARTITION_CLASSES`               | `parallel.partition.gp.classes`               | comma-separated class names                                                                                     |
| `IMPY_GC_MODE`                         | `execution.gc.mode`                           | `none` / `freeze` / `freeze_periodic`                                                                           |
| `IMPY_GC_REFREEZE_STEPS`               | `execution.gc.refreeze_steps`                 | positive integer                                                                                                |
| `IMPY_STORE_STRAIN_TENSORS`            | `debug.store_strain_tensors`                  | 0 / 1                                                                                                           |
| `IMPY_FRIC_DEBUG`                      | `debug.fric_debug`                            | 0 / 1                                                                                                           |
| `IMPY_KINK_DIAGNOSTIC`                 | `debug.kink_diagnostic`                       | 0 / 1                                                                                                           |
| `IMPY_DC_DEBUG`                        | `debug.dc_debug`                              | 0 / 1                                                                                                           |
| `IMPY_PD_PROBE`                        | `debug.pd_probe`                              | 0 / 1                                                                                                           |
| `IMPY_OPPOSITE_OVERLAP`                | `debug.opposite_overlap`                      | 0 / 1                                                                                                           |
| `IMPY_RESIDUE_DUMP_STEP`               | `debug.residue_dump_step`                     | integer >= -1                                                                                                   |
| `OMP_WAIT_POLICY`                      | `execution.omp_wait_policy`                   | `ACTIVE` / `PASSIVE`                                                                                            |

#### Runtime settings outside the configuration

A few variables are runtime settings, not JSON case fields:

- `BLIS_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and the
  native OpenMP variables: the CLI pins BLAS to one thread; use
  `execution.threads` for serial native kernels.
- `IMPY_CONTACT_REPLY_POOL` and `GOMP_SPINCOUNT`: see
  [`parallel`](#parallel) and the
  [execution guidance](../installation.md#mpi-execution).
- `IMPY_CONTACT_FACE_RECHECK=1`, read by the native contact module at
  import, recomputes reused contact-face results and stops on a mismatch.
- `IMPY_METIS_PREFIX`: the installation prefix (with `include/metis.h` and
  `lib/libmetis.so`) of the METIS used by the `gp` partition policy.
  Without it, the Python environment's prefix is tried first, then PETSc's
  installation (`$PETSC_DIR/$PETSC_ARCH`).

`IMPY_CONTACT_REPLY_POOL`, `GOMP_SPINCOUNT` and `IMPY_CONTACT_FACE_RECHECK`
are not recorded in the run files; keep them with the job script.

#### Rejected variables

The `IMPY_` prefix is reserved. Any `IMPY_*` name outside the lists on this
page is rejected as unrecognized, and the message names the nearest
recognized variable when one is close. `IMPY_BUILD_JOBS`, read by the build
scripts, is accepted at run time.

Variables for unavailable models and fixed internal options are rejected
when set, even to `0`:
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

Every parameter is checked against the range in its table row, and numeric
controls must be finite where applicable. Some settings are also checked
against each other:

- **Ordering of the limits.**
  `j_min <= j_inv_min <= j_gp_abort < j_comp_min <= validity_j_min <= 1`
  and `0 < sigma_gp_abort < validity_sigma_min <= 1`.
- **Distortion control.** The DC force and corner settings keep their domain
  checks even when the option that consumes them is off.
- **Taylor mode** rejects a rigid projectile, multiple projectiles, an
  assembly target and an explicit non-TAYLOR_PLATE target card.
- **One-point integration** requires native kernels and rejects strain-rate
  viscosity and force DC. Any hourglass selection other than off requires
  `model.irs_order=0`; material hourglass has the restrictions in
  [`regularization`](#regularization).
- **Input files.** The standard and advanced paths must differ. Names
  prefixed with `_` are ignored metadata.

The [compatibility tables](configuration_index.md#compatibility-and-activation)
list the options that require or exclude each other.

### Fixed implementation choices

A few choices are not configurable:

- The driver uses first-order vertex displacement elements.
- Contact includes newly exposed boundary faces, uses uncapped penalty forces
  without added contact inertia, and starts an unswept initial overlap
  unloaded.
- MPI requires native kernels and uses a base OpenMP budget of one thread per
  rank; lending can temporarily use the CPUs of other ranks. BLAS stays at
  one thread.
- The finite-field checks and the arithmetic safeguards cannot be disabled.

## Python API and execution flow

The command-line driver is a thin layer over a Python API that you can call
from your own script. The
[API example](../../demo/imppy/gmsh_dolfiny/contact_api.py) shows a complete
lifecycle of mesh, solver and output, and its
[launch command](../installation.md#python-library-use) uses the same
environment as the CLI.

### Build the configuration

Configure the process-wide native settings before the numerical imports, as
the example does. Then build the configuration in two calls:

- `ConfigInput.load` reads the files and the environment overrides.
- `build_config(inputs=inputs)` copies that snapshot, applies the presets and
  the forced mode values, derives properties and validates the resulting
  `Config`.

Treat the configuration as read-only. Its records are frozen, but that does
not make their nested dictionaries or arrays immutable.

### Step, finish and write output

**Construct the solver.** `ExplicitSolver(cfg, mesh, ...)` takes a prepared
`GmshMesh`. Pass `fixed_boundary=cfg.clamped_boundaries` to apply the
supports of the case; the API default is the literal group `"clamp"`. Nodal
arrays are component-major: `(3, local_vertices)`, or a flattened vector of
length `3*local_vertices`. They can include ghosts. The body labels are 0 for
the target and 1 for the projectile.

**Advance.** `advance(target)` attempts one interval toward an absolute time
in seconds and returns the accepted duration. Repeat the call with the same
target until it is reached. Under MPI, every rank calls with the same
configuration, mode and target.

**Handle a failure.** On an ordinary exception in a step or in `finish()`,
`failure_handling="restore"` restores the preceding state in memory;
diagnostic file writes are not rolled back. The CLI uses `"invalidate"`: a
failed operation makes the live state unavailable. Errors detected before
stepping, and agreed `StopRequested` requests, leave the accepted state
usable. Asynchronous interruptions require application-level handling.

**Finish and observe.** `finish()` closes the endpoint work without another
material update or time advance; a successful closure is idempotent.
`observation()` returns a reduced summary: its displacement time is the
accepted endpoint, its velocity is staggered, and contact has its own sample
time. Neither method creates a terminal status.

<a id="terminal-momentum-balance"></a>

The [momentum assessment](output.md#momentum-balance) defines the driver's
terminal balance and its coverage.

**Write output.** Call `RunOutput.step()` after accepted advances and
`observe()` at the cadence you want. These methods do not schedule the
solver. If the final step was already observed, refresh it after `finish()`
with `observe(replace_last=True)`; otherwise use `observe()` for the new
endpoint. Close the output on every rank before releasing the mesh, also on
failure. After an interrupted trial, suppress live tail sampling with
`close(accepted_state=False)`.

### Sample frames yourself

`FrameSampler.sample()` returns local point and cell dictionaries; some of
their values are views of live arrays. The collective writer copies owned
rows before asynchronous I/O. Copy the sampled arrays yourself if you keep
them across advances. The serial `VTKHDFOutput` accepts canonical global
arrays and performs no MPI operations. See
[output time levels and schemas](output.md#observation-times-and-meanings).
