# How IMPPY runs a case

IMPPY reads an [input pair](#the-input-pair), builds or imports a mesh and
advances it [one step at a time](#one-time-step). After a run, check
[how it ended](#how-a-run-ends) and [what the solver measured](#judging-a-result).
The [glossary](#glossary) explains the terms used throughout the manual.

## The case

- The **projectile** (`bullet`) is the moving body. It deforms by default.
  A case can also use a rigid projectile or several identical projectiles.
- The **target** is a single `plate` or an `assembly` of two plates bonded
  by flanged posts (bushings).

Generated targets have their impact face at z = 0. By default the projectile
moves from below that face toward +z and the four plate edges are fixed.
Other orientations are supported.

Gmsh generates the mesh or reads a [supplied mesh](configuration_reference.md#supply-a-mesh).
The solver supports first-order hexahedra (HEX8), wedges (WEDGE6) and
tetrahedra (TET4). Each body uses one [material card](configuration_reference.md#materials)
from `materials.json` for elasticity, Johnson–Cook strength and, where
available, damage and thermal data.

## The input pair

Both JSON files are required. The standard file holds common case settings
and the advanced file holds numerical and execution settings. A field can
appear in either file, but only once. Omitted fields take their defaults or
preset values.

[Check the resolved configuration](configuration_reference.md#prepare-an-input)
before you [run a case](running.md#run-a-case). IMPPY applies overrides and
rejects unknown fields, invalid values and unsupported combinations before
meshing. The [configuration index](configuration_index.md) lists the fields
and compatible options.

## How the work is executed

Small serial checks can use Python. Native C++ kernels handle contact,
material updates and time integration, with OpenMP threads in serial
(`execution.threads`). [MPI execution](running.md#mpi-execution) requires
native kernels and at least three ranks. Each worker starts with one
computational thread. [Reply teams and core lending](#execution) can use
additional CPU capacity. These choices preserve the formulation, though
floating-point sums can vary.

## One time step

[Explicit central differences](theory.md#the-explicit-increment) use lumped
nodal inertia. The displacement update needs no global stiffness solve.
Optional constraint corrections have their own solves.

1. **Propose a step** from the material, contact and control bounds and their
   safety factors.
2. **Assemble forces** from material stress, nodal penalty contact and
   enabled numerical controls. The new contact evaluation can shorten the step.
3. **Move the mesh.** Advance nodal velocities, apply any constraint
   projections, then update displacements.
4. **Check the trial state** for nonfinite values, invalid cells and local
   collapse. Apply the [removal and retention rules](#keeping-cells-valid).
5. **Update the material** at each integration point, including plastic flow,
   damage and any thermal response.
6. **Accept the step** once material and removal updates are committed and
   the final element-average and step checks pass. Advance the clock and
   sample output at the configured intervals.

Histories and visualization frames sample **accepted states** at
[several time levels](output.md#observation-times-and-meanings). Diagnostic
files can retain records of a rejected trial.

## Keeping cells valid

A cell can fold between material points even when its average volume looks
acceptable. IMPPY [checks all three scales](theory.md#element-geometry-measures).
A failed geometry check stops the run unless a removal rule or a documented
[retention exception](theory.md#cell-removal) applies.

| Settings                  | Effect                                                                 |
| ------------------------- | ---------------------------------------------------------------------- |
| `erosion`, `model.damage` | Remove cells after material failure, collapse or excessive distortion. |
| `distortion`              | Resist distortion by correcting velocities or adding forces.           |
| `regularization`          | Damp shocks and suppress spurious modes of one-point integration.      |

Damage follows the card's fracture law. Numerical removal can delete
unfailed material, changing energy, momentum and contact surfaces. Compare
the [model options](configuration_reference.md#choosing-a-model-path) and
check removals by rule in `run_status.json`.

## How a run ends

Read `run_status.json` alongside the exit code and console log. Early
failures or abrupt process loss can leave the record missing or stale.

- **End time reached.** With no stability reasons the status is `COMPLETED`.
  Any reason changes it to `COMPLETED_CHECKS_NOT_PASSED`.
- **Failure.** The command-line driver stops on a rejected trial without
  retrying. It reports the last accepted time and the error when possible.
  Setup, stepping, output or cleanup failures can yield `ABORTED_ERROR`,
  `ABORTED_OUTPUT` or `ABORTED_CLEANUP`.
- **Coordinated interruption.** A wall limit or SIGTERM during stepping can
  produce `ABORTED_INTERRUPTED`.

Output files cannot restart a run. See [When a run stops](output.md#when-a-run-stops)
for recovery steps.

## Judging a result

Start with `stability_reasons` for failed or incomplete checks on energy,
momentum, step bounds and contact. **Only this list changes the completion
label.** Even for `COMPLETED`, review the other [assessments](output.md#assessment-codes).

| Record                    | What to check                                                                       |
| ------------------------- | ----------------------------------------------------------------------------------- |
| `reporting_flags`         | Which advisory events or threshold crossings occurred?                              |
| `model_validity`          | Which deformation and material-strain limits were available and which were crossed? |
| `model_scope`             | Which physical effects does this configuration include or omit?                     |
| `consistency_limitations` | Which estimates lack a mathematical guarantee?                                      |

[Read the result](output.md#reading-a-result) in light of the
[model boundaries](theory.md#model-boundaries). Physical accuracy also
depends on material calibration, experimental validation and sensitivity to
the discretization and numerical controls.

## Glossary

[Mesh](#bodies-and-mesh) · [Time stepping](#time-stepping) ·
[Checks](#checks) · [Material](#material) · [Contact](#contact) ·
[Removal and distortion](#removal-and-distortion-control) ·
[Energy](#energy-accounting) · [Execution](#execution)

### Bodies and mesh

| Term                 | Meaning                                                                                                                                                             |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Projectile, `bullet` | Moving body. In `model_scope`, `CORE` or `BULLET` identifies its material.                                                                                          |
| Target, `plate`      | Struck structure. In `model_scope`, `PLATE` identifies its material.                                                                                                |
| Material point, GP   | Gauss point where the solver evaluates the material law.                                                                                                            |
| IRS                  | [Integration-rule selection](theory.md#integration-over-the-cell). `model.irs_order` controls material sampling without changing displacement interpolation.        |
| Orphan node          | Node with no surviving physical mass after cell removal. `erosion.orphan_node_treatment` controls its inertia.                                                      |
| `h_contact`          | Shortest vertex distance on a plate-bottom face, floored at the shortest vertex distance in any cell. It scales contact depths, retention and reference quantities. |
| `c_wave`             | Larger reference P-wave speed of the two bodies, including projectile density scaling. Contact and corner-force formulas for one body use its own speed.            |

### Time stepping

| Term                     | Meaning                                                                                                                                                                                      |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Accepted state           | Committed state after a successful increment.                                                                                                                                                |
| Accepted prefix          | All accepted steps before a stop. The clock and histories identify them even if a rejected trial invalidates the live state.                                                                 |
| Staggered                | Displacements at step ends and velocities at half steps. Energy accounts combine both.                                                                                                       |
| Input and state checks   | Checks on the input pair, MPI launch, mesh or trial step before use ([run status](output.md#run-status)).                                                                                    |
| Restoring library call   | With the default `failure_handling="restore"`, `ExplicitSolver.advance` restores the accepted state in memory after a rejected trial. The command-line driver uses `"invalidate"` and stops. |
| `initial_kinetic_energy` | Starting kinetic energy used to scale several assessment thresholds.                                                                                                                         |

### Checks

| Term             | Meaning                                                                                                                                                                                                                           |
| ---------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Whole-cell check | Bounds the deformation-gradient determinant throughout each retained cell against `limits.abort.cell_jacobian_min`, subject to retention exceptions. It covers the endpoint only and excludes intercell overlap and self-contact. |
| Guaranteed bound | Proof over an entire cell or face, with a rounding allowance. An undecided check cannot pass. Valid geometry alone cannot guarantee every [contact projection](theory.md#search-and-exposed-boundary-continuation).               |
| Collective check | MPI reduction that shares any failure so all ranks accept or reject together.                                                                                                                                                     |

### Material

| Term            | Meaning                                                                                                                                                                                            |
| --------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GN              | [Green–Naghdi stress rate](theory.md#objective-trial-stress).                                                                                                                                      |
| PEEQ, EQP       | Accumulated equivalent plastic strain.                                                                                                                                                             |
| Damage model    | Johnson–Cook initiation followed by fracture-energy degradation. `model.damage.*` enables it per body.                                                                                             |
| Thermal Level 1 | `model.thermal.enable` adds adiabatic heating. Strength and damage use a temperature frozen over the step.                                                                                         |
| Thermal Level 2 | `model.thermal.dilatation` adds thermal expansion to Level 1, with reversible exchange between temperature and volume (`thermal_exchange`).                                                        |
| Fused update    | Single native call for an athermal `hypo` update. Material hourglass control, rigid or Taylor cases and the diagnostics `pd_probe`, `store_strain_tensors` and `kink_diagnostic` each preclude it. |
| Taylor          | [Taylor-bar cross-check](configuration_reference.md#taylor-cross-check) with `benchmark.case="taylor"`. A flat-ended deformable bar strikes the elastic `TAYLOR_PLATE` anvil.                      |

### Contact

| Term                | Meaning                                                                                                                                                                                               |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Slave, master       | Constrained nodes and opposing faces, respectively. [`contact.role`](configuration_reference.md#contact) assigns the two sides.                                                                       |
| `layer_thickness`   | Surface layer thickness on the constrained side used in [approach damping](theory.md#approach-damping). The default `bullet_slave` uses the projectile layer and `plate_slave` uses the target layer. |
| `max_penetration`   | Largest penetration among active contact pairs ([monitor columns](output.md#numeric-file-columns)).                                                                                                   |
| KIN                 | Velocity-level contact constraint solve for a rigid projectile.                                                                                                                                       |
| Handover depth      | Gap scale for switching to KIN. It gives no penetration accuracy guarantee.                                                                                                                           |
| Contact diagnostics | Extra output from [`debug.contact_diagnostics`](configuration_reference.md#debug).                                                                                                                    |

### Removal and distortion control

| Term                 | Meaning                                                                                                                                                   |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Projectile-fold rule | [Automatic removal](configuration_reference.md#projectile-fold-rule) of projectile cells with exactly confirmed folds under plate-only geometric erosion. |
| DC                   | [Distortion control](theory.md#distortion-control).                                                                                                       |
| Corner force         | Force resisting a corner's approach to the plane through its three neighbouring vertices.                                                                 |
| PGS, SOR             | Projected Gauss–Seidel and successive over-relaxation.                                                                                                    |
| KKT                  | Karush–Kuhn–Tucker conditions, including feasibility, stationarity and complementarity.                                                                   |
| Colour               | MPI group of cells sharing no vertices. Impulse sweeps update one colour's constraint rows at a time.                                                     |

### Energy accounting

| Term                                    | Meaning                                                                                                                                         |
| --------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| Energy transfers                        | Cumulative dissipation, numerical work, removed energy and thermal exchange in [`history.jsonl`](output.md#energy-transfers).                   |
| Recorded work                           | Work booked for an accepted step. Terms requiring both endpoint forces close one step later or at finalization.                                 |
| `accounted_energy_with_contact_storage` | Sampled accounted energy including contact spring storage ([monitor columns](output.md#numeric-file-columns)).                                  |
| `numerical_work`                        | Total artificial work. `strain_rate_viscosity_work_share` gives the strain-rate-viscosity share ([work terms](output.md#numeric-file-columns)). |
| `material_hg_work_corr`                 | Difference between returned-force work and material-point work under material hourglass control.                                                |

### Execution

| Term                | Meaning                                                                                                                                                                     |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Coordinator, worker | MPI rank zero coordinates and owns no cells. The other ranks are workers and own the cells.                                                                                 |
| Reply team          | OpenMP threads answering one rank's native nodal contact queries. `parallel.contact.reply_threads` sets the team size.                                                      |
| Core lending        | During a [lending window](configuration_reference.md#reply-teams-and-core-lending), waiting MPI ranks let another rank's reply team or fused update use their logical CPUs. |
| GC                  | Python garbage collection.                                                                                                                                                  |
