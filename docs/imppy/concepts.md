# How IMPPY runs a case

Read this page before setting up a case. It connects the input, time
integration, stopping conditions and numerical assessments, then defines
the manual's terms in a [glossary](#glossary).

## The case

An impact case contains a projectile and a target.

- The **projectile** is the moving body. Input and output names spell it
  `bullet`. It is deformable unless you make it rigid, and one case can launch
  several identical projectiles.
- The **target** is the struck structure: a single `plate`, or an `assembly`
  of two plates bonded by flanged posts (bushings).

Generated targets have their impact face at z = 0. In the default normal
shot, the projectile starts below it and travels toward +z. Other projectile
orientations are supported. The default plate support fixes its four edges.

Gmsh builds the mesh from the geometry settings, or reads a mesh you supply.
Cells are hexahedra (HEX8), wedges (WEDGE6) and tetrahedra (TET4) with linear
displacement. Each body takes one **material card** from `materials.json`: its
elastic constants, a Johnson–Cook strength law and, when the card provides
them, a damage law and thermal data.

## The input pair

A case is described by two JSON files, a _standard_ file for the settings most
cases change and an _advanced_ file for numerical and execution settings.
Together they form one configuration: a field goes in either file, never both.
A field you omit keeps its default.

Before meshing, IMPPY resolves defaults, presets and overrides, then rejects
unknown keys, invalid values and unsupported combinations. Inspect the
resolved configuration before running.

The [configuration reference](configuration_reference.md) explains how to
write the pair; the [configuration index](configuration_index.md) lists every
field.

## One time step

IMPPY uses explicit central differences and lumped nodal inertia. The
displacement update needs no global stiffness solve; optional constraint
corrections do involve solves. Each increment is a trial until its checks pass:

1. **Select the step size.** Current material, contact and control operators
   supply bounds, using the configured safety factors. Fresh contact
   evaluation can reduce the proposed step further.
2. **Evaluate the forces.** Material stress gives the internal force. Contact
   adds penalty forces where surface nodes of one body penetrate the faces of
   the other. Viscosity, hourglass control and distortion control add their
   numerical forces.
3. **Move the mesh.** Nodal velocities advance, optional constraint
   projections correct them, and the displacements follow.
4. **Check the trial state.** Apply finite-state and geometry checks,
   including the configured removal rules and whole-cell retention exceptions.
5. **Update the material.** At each material point the solver computes the
   plastic flow, the damage and, when enabled, the temperature.
6. **Commit and accept.** Commit the material and removal updates, then
   advance the accepted clock. Sample output at the configured cadence.

Ordinary histories and visualization frames describe **accepted states**,
with the time levels explained in the output guide. Diagnostic records can
also describe rejected trials; file writes are not rolled back.

If a check fails, the step is **rejected**. The command-line driver does not
retry with a smaller step: it stops, records the last accepted time and
reports why. The [theory](theory.md#the-explicit-increment) gives the scheme
and its step bounds.

## Keeping cells valid

Impact can fold or invert cells. Configured removal rules can remove them;
otherwise failed geometry checks stop the run, subject to the documented
retention exceptions. Three groups of settings govern this treatment:

| Family                 | What it does                                                                                                 | Settings                  |
| ---------------------- | ------------------------------------------------------------------------------------------------------------ | ------------------------- |
| **Removal**            | Deletes cells: those whose material has failed, and those a numerical rule finds collapsed or too distorted. | `erosion`, `model.damage` |
| **Distortion control** | Keeps cells and resists their distortion, by correcting velocities or by adding barrier forces.              | `distortion`              |
| **Stabilization**      | Damps shocks and suppresses the spurious modes of one-point integration.                                     | `regularization`          |

Removal by material damage follows the card's fracture law. The other removal
rules are _numerical_: they can delete material that has not failed, which
changes the energy, the momentum and the contact surfaces of the model. IMPPY
counts every removal by rule so that you can see how much of the response it
shaped. [Choosing a model path](configuration_reference.md#choosing-a-model-path)
compares the options.

## How a run ends

A run ends in one of three ways:

- It **reaches the end time**. `COMPLETED` means no stability reason was
  raised; otherwise it is `COMPLETED_CHECKS_NOT_PASSED`. Read each assessment's
  coverage before drawing conclusions.
- A step is **rejected**, or a handled setup/output failure occurs. The status is one of
  `ABORTED_ERROR`, `ABORTED_OUTPUT` and `ABORTED_CLEANUP`.
- A **coordinated interruption** is recorded as `ABORTED_INTERRUPTED`, for
  example after the driver's wall limit or SIGTERM during stepping.

Early rejections and abrupt process loss can leave no status or an older
record. Always read it together with the process exit code and console log.

A stopped run cannot be restarted: the output files are observations, not
checkpoints. [When a run stops](output.md#when-a-run-stops) lists the
conditions and what to do about each.

## Judging a result

Reaching the end time is the beginning of the assessment, not the end of it.
`run_status.json` separates these findings, and only the first changes
the completion label:

| Finding              | Meaning                                                                                                                       | Record                    |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------- | ------------------------- |
| **Stability reason** | A numerical check failed, or lacked the data to pass: energy drift, momentum balance, a stability bound, contact penetration. | `stability_reasons`       |
| **Reporting flag**   | An advisory event or threshold crossing.                                                                                      | `reporting_flags`         |
| **Model validity**   | An observation crossed a configured deformation or material-strain limit; coverage states which criteria were available.      | `model_validity`          |
| **Model scope**      | What the selected model includes and omits, stated from the configuration.                                                    | `model_scope`             |
| **Check coverage**   | A mathematical limitation of a configured estimate.                                                                           | `consistency_limitations` |

Completion does not establish physical accuracy. Material calibration,
experimental validation, and sensitivity to mesh, step size, contact penalty
and stabilization belong to the case author. IMPPY reports its numerical
checks and their coverage.
[Reading a result](output.md#reading-a-result) shows where to look.

## How the work is executed

These execution choices preserve the selected mechanical formulation;
floating-point summation can differ.

- **Kernels.** The heavy loops exist as Python reference code and as native
  C++ modules for contact, material update and time integration. Python is
  enough for small checks; use the native kernels for anything larger.
- **Serial or MPI.** Native serial kernels can use OpenMP threads
  (`execution.threads`). MPI needs native kernels and at least three ranks:
  rank zero coordinates and owns no cells. Each worker has a base budget of
  one computational thread; contact reply teams can use more when CPU
  capacity permits.
- **Core lending.** Under MPI, ranks that are waiting can lend their CPU to a
  rank that is busy with contact or material work.

The [installation guide](../installation.md) covers the launch commands.

## Glossary

Terms are grouped by topic. Names in `code font` are spelled as they appear in
inputs and outputs.

### Bodies and mesh

| Term                 | Meaning                                                                                                                                                                                                               |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Projectile, `bullet` | The moving impact body. `bullet` is its spelling in parameters and outputs.                                                                                                                                           |
| Target, `plate`      | The struck structure. In `model_scope` codes, `PLATE` names the target material and `CORE` or `BULLET` the projectile material.                                                                                       |
| Material point, GP   | A Gauss point: the point inside a cell where the material law is evaluated.                                                                                                                                           |
| IRS                  | Integration-rule selection, `model.irs_order`: how many material points a cell has. A higher point count does not make the element higher order.                                                                      |
| Orphan node          | A node whose surviving (physical) mass is zero after its cells were removed. `erosion.orphan_node_treatment` sets what happens to it.                                                                                 |
| `h_contact`          | The contact length: the shortest vertex distance on any plate-bottom face, floored at the shortest vertex distance of any cell. It scales depths, retention and reference quantities; it is not a penalty you select. |
| `c_wave`             | The larger of the two bodies' reference P-wave speeds, with the projectile at its scaled density. Formulas for one body (contact, corner force) use that body's own speed.                                            |

### Time stepping

| Term                     | Meaning                                                                                                                                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Accepted state           | The committed state after a successful increment. Ordinary histories and visualization sample it; diagnostic records can include trials.                                                                                    |
| Accepted prefix          | The accepted steps before a stop. A rejected trial can make the live state unusable; the accepted clock and the retained histories still identify this prefix.                                                              |
| Staggered                | The time levels of central difference: displacements at step ends, velocities at half steps. Energies combine both.                                                                                                         |
| Input and state checks   | Software checks of an input pair, MPI launch, mesh or trial step before use ([run status](output.md#run-status)).                                                                                                           |
| Restoring library call   | An `ExplicitSolver` advance with the library default `failure_handling="restore"`: a rejected step restores the accepted state in memory. The command-line driver uses `"invalidate"` instead and stops at a rejected step. |
| `initial_kinetic_energy` | The kinetic energy at the start of the run, the reference for several assessment thresholds.                                                                                                                                |

### Checks

| Term             | Meaning                                                                                                                                                                                                                                                           |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Whole-cell check | Bounds the deformation-gradient determinant throughout retained cells against `limits.abort.cell_jacobian_min`, subject to removal/retention rules. It does not test the intervening trajectory, overlap between cells or self-contact.                           |
| Guaranteed bound | A bound, including a reserve for rounding, that proves a property throughout a cell or face. An undecided result is not a pass. A valid cell or face does not by itself guarantee every [contact projection](theory.md#search-and-exposed-boundary-continuation). |
| Collective check | Under MPI, a reduction that tells every rank whether any rank failed, so that all ranks accept or reject together.                                                                                                                                                |

### Material

| Term            | Meaning                                                                                                                                                                                                                                               |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GN              | The Green–Naghdi stress rate.                                                                                                                                                                                                                         |
| PEEQ, EQP       | Accumulated equivalent plastic strain.                                                                                                                                                                                                                |
| Damage model    | A body's damage path: Johnson–Cook initiation plus the fracture-energy record on its card. It is active when `model.damage.*` enables that body.                                                                                                      |
| Thermal Level 1 | `model.thermal.enable`: adiabatic heating, with the Johnson–Cook strength and damage laws reading a temperature frozen over each step.                                                                                                                |
| Thermal Level 2 | `model.thermal.dilatation`: Level 1 plus thermal expansion, with reversible exchange between temperature and volume (the `thermal_exchange` term).                                                                                                    |
| Fused update    | The single native call that updates an athermal `hypo` material point. Native kernels use it unless material hourglass, a rigid or Taylor projectile, or one of the diagnostics `pd_probe`, `store_strain_tensors` and `kink_diagnostic` is selected. |
| Taylor          | The Taylor-bar cross-check, `benchmark.case="taylor"`: a flat-nosed deformable projectile against the elastic `TAYLOR_PLATE` anvil ([Taylor cross-check](configuration_reference.md#taylor-cross-check)).                                             |

### Contact

| Term                | Meaning                                                                                                                                                                                                   |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Slave, master       | In nodal contact, the constrained nodes (slave) and the opposing surface faces (master). [`contact.role`](configuration_reference.md#contact) selects which body supplies each.                           |
| `layer_thickness`   | Thickness of the constrained node's surface layer, used in the contact damping time constant. The layer belongs to the projectile under the default `bullet_slave` and to the target under `plate_slave`. |
| `max_penetration`   | The largest penetration among active contact pairs ([monitor columns](output.md#numeric-file-columns)).                                                                                                   |
| KIN                 | The velocity-level contact constraint solve of a rigid projectile.                                                                                                                                        |
| Handover depth      | The gap scale at which contact passes to the rigid velocity-level constraint solve. It is not a measure of penetration accuracy.                                                                          |
| Contact diagnostics | The output that `debug.contact_diagnostics` adds ([`debug`](configuration_reference.md#debug)).                                                                                                           |

### Removal and distortion control

| Term                 | Meaning                                                                                                                                                              |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Projectile-fold rule | Automatic removal of projectile cells whose fold is confirmed exactly, under plate-only geometric removal ([rule](configuration_reference.md#projectile-fold-rule)). |
| DC                   | Distortion control.                                                                                                                                                  |
| Corner force         | A distortion force that resists a cell corner approaching the plane through its three neighbouring vertices.                                                         |
| PGS, SOR, KKT        | Projected Gauss–Seidel; successive over-relaxation; the Karush–Kuhn–Tucker conditions of feasibility and complementarity.                                            |
| Colour               | Under MPI, a group of cells that share no vertex. An impulse sweep updates the constraint rows of one colour at a time.                                              |

### Energy accounting

| Term                                    | Meaning                                                                                                                                                             |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Energy transfers                        | The run's cumulative dissipation, numerical work, removed energy and thermal exchange, written to `history.jsonl` ([energy transfers](output.md#energy-transfers)). |
| Recorded work                           | Work added to a cumulative term for an accepted step. A term that needs the force at both ends of the step is recorded one step later, or at finalization.          |
| `accounted_energy_with_contact_storage` | The sampled accounted energy including contact spring storage ([monitor columns](output.md#numeric-file-columns)).                                                  |
| `numerical_work`                        | The total artificial work. `strain_rate_viscosity_work_share` is its strain-rate-viscosity share ([work terms](output.md#numeric-file-columns)).                    |
| `material_hg_work_corr`                 | Under material hourglass control, the difference between the work of the returned force and the work at the material points.                                        |

### Execution

| Term                | Meaning                                                                                                                                                                         |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Coordinator, worker | Under MPI, rank zero coordinates and owns no cells; the other N−1 ranks are workers and own the mesh cells.                                                                     |
| Reply team          | The OpenMP threads that answer one rank's native nodal contact queries. `parallel.contact.reply_threads` sets its size.                                                         |
| Core lending        | Under MPI, ranks waiting in a lending window run another rank's reply team, or its fused update, on their own logical CPUs ([`parallel`](configuration_reference.md#parallel)). |
| GC                  | Python garbage collection.                                                                                                                                                      |
