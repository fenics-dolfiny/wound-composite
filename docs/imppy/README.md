# IMPPY documentation

IMPPY uses explicit finite elements to model three-dimensional solids under
rapid loading. It supports large deformation, plasticity, damage, material
removal and frictional contact. Gmsh generates or reads the mesh. DOLFINx
supplies finite-element data.

## Start here

1. [Install the packages](../installation.md) and build the native modules.
2. [Run the small example](running.md#run-a-case) in serial.
3. [Read the result](output.md#reading-a-result) to check completion and numerical consistency.

See [how IMPPY runs a case](concepts.md) for the time loop, reasons a
simulation can stop and the [glossary](concepts.md#glossary).

## Look something up

| Task                       | Guide                                                                                                                                                                                                   |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Start a case               | [Examples](../../demo/imppy/README.md) · [Input pair](configuration_reference.md#prepare-an-input) · [Supply a mesh](configuration_reference.md#supply-a-mesh)                                          |
| Choose settings            | [Field index](configuration_index.md#input-field-index) · [Compatibility tables](configuration_index.md#compatibility-and-activation) · [Model paths](configuration_reference.md#choosing-a-model-path) |
| Check a value              | [Parameters](configuration_reference.md#parameters-by-section) · [Environment overrides](configuration_reference.md#environment-overrides)                                                              |
| Run in parallel            | [MPI](running.md#mpi-execution) · [Slurm](running.md#running-on-a-cluster)                                                                                                                              |
| Use Python                 | [Script](python_api.md) · [Solver API](configuration_reference.md#python-api-and-execution-flow)                                                                                                        |
| Transfer loads to the core | [Live callback](python_api.md#send-loads-to-the-core-live) · [Saved loads](python_api.md#replay-a-saved-history)                                                                                        |
| Interpret a run            | [Status](output.md#run-status) · [Codes](output.md#assessment-codes) · [Stops](output.md#when-a-run-stops)                                                                                              |
| Inspect results            | [Histories](output.md#histories-and-tables) · [Visualization](output.md#visualization)                                                                                                                  |
| Check the formulation      | [Theory](theory.md) · [Model limits](theory.md#model-boundaries)                                                                                                                                        |

## Conventions

Inputs and outputs use SI units unless stated otherwise. The manual calls
the two bodies _projectile_ and _target_. Settings and output names often
use `bullet` and `plate`. A dotted name such as `contact.kn_beta` denotes an
input field. `IMPY_KN_BETA` is an environment variable.
