# IMPPY documentation

IMPPY simulates impact: a projectile striking a plate or a bushed assembly,
with large deformation, plasticity, damage and material removal, frictional
contact, and serial or MPI execution. This manual takes you from a fresh
checkout to a result you can assess.

## Start here

Read these in order the first time.

1. **[Install and run](../installation.md)**. Prepare the container, build the
   native modules, check them and run the small example.
2. **[How IMPPY runs a case](concepts.md)**. The picture behind everything
   else: the case, the time step, why a run stops and how a result is judged.
3. **[Set up a case](configuration_reference.md)**. Write the input pair,
   choose the numerical treatment and supply a mesh.
4. **[Read the result](output.md)**. Check the status and the numerical
   assessments, then find your response quantities and fields.

## Look something up

| You want to                                          | Go to                                                                                               |
| ---------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| Find a field, its default and the file it belongs in | [Configuration index](configuration_index.md#input-field-index)                                     |
| Know which options work together                     | [Compatibility tables](configuration_index.md#compatibility-and-activation)                         |
| Understand a parameter                               | [Configuration reference](configuration_reference.md#parameters-by-section)                         |
| Override a setting from the environment              | [Environment overrides](configuration_reference.md#environment-overrides)                           |
| Launch under MPI or on a cluster                     | [MPI execution](../installation.md#mpi-execution), [Slurm](../installation.md#running-on-a-cluster) |
| Decode a status, a reason or a flag                  | [Run status](output.md#run-status), [assessment codes](output.md#assessment-codes)                  |
| Find out why a run stopped                           | [When a run stops](output.md#when-a-run-stops)                                                      |
| Find a column or a field in an output file           | [Histories and tables](output.md#histories-and-tables)                                              |
| Open the fields in ParaView or PyVista               | [Visualization](output.md#visualization)                                                            |
| Read the equations and the model's limits            | [Theory](theory.md), [model boundaries](theory.md#model-boundaries)                                 |
| Run a case from a Python script                      | [Example](python_api.md), [API reference](configuration_reference.md#python-api-and-execution-flow) |
| Transfer bushing loads to another model              | [Live loads](python_api.md#send-loads-to-the-core-live), [file](output.md#bushing-load-file)        |
| Look up a term                                       | [Glossary](concepts.md#glossary)                                                                    |

## Conventions

- Inputs and outputs use SI units unless stated otherwise: metres, seconds,
  kilograms, pascals, joules and kelvins.
- Prose says _projectile_ and _target_; parameter and output names say
  `bullet` and `plate`.
- A dotted name such as `contact.kn_beta` is a field of the input pair. A
  name such as `IMPY_KN_BETA` is an environment variable.
- Commands run from the checkout root, inside the IMPPY container
  ([Install and run](../installation.md)).
