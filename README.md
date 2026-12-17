# Wound-composite and IMPPY

Use `wound_composite` to lay out and mesh a wound composite core. Use
`imppy` to simulate solids under rapid loading. The packages share a Python
environment and can run independently or exchange bushing loads.

## Install and run

Start with the [shared installation guide](docs/installation.md).
It covers Docker and Apptainer, the dependencies for each package and a
short check of the installation.

| Task                                                    | Start here                                                                                       |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| Generate a core layout, inspect its geometry or mesh it | [Core examples](docs/core/README.md)                                                             |
| Run a solid dynamics case from the command line         | [First IMPPY run](docs/imppy/running.md#run-a-case)                                              |
| Launch on multiple CPUs or submit a Slurm job           | [MPI](docs/imppy/running.md#mpi-execution) · [Slurm](docs/imppy/running.md#running-on-a-cluster) |
| Advance the solver one step at a time                   | [Python example](docs/imppy/python_api.md#run-a-case-from-a-script)                              |

## Transfer loads to the core

IMPPY can supply forces and moments at the bushings of a core layout.
The transfer is one way. The core response does not change the IMPPY run.

- [Receive loads live](docs/imppy/python_api.md#send-loads-to-the-core-live) in a callback after each accepted step.
- [Replay a saved history](docs/imppy/python_api.md#replay-a-saved-history) on a different time grid. The example includes a synthetic load you can try without running a simulation.

## Documentation

- [Core model](docs/core/README.md) · layouts, meshes and a nonlinear grid example
- [IMPPY manual](docs/imppy/README.md) · [settings and compatibility](docs/imppy/configuration_index.md), [results](docs/imppy/output.md) and [theory](docs/imppy/theory.md)

## Development checks

See [builds and tests](docs/development.md) to check one package, run both
test suites, measure coverage or rebuild a native module.

## License

Author of IMPPY — Camilo Andrés SUAREZ AFANADOR.
Copyright (C) 2026 University of Luxembourg.

IMPPY's first-party code is licensed under [LGPL-3.0-or-later](imppy/LICENSE).
See [COPYING](imppy/COPYING), the [author and copyright notice](imppy/NOTICE)
and [third-party notices](imppy/THIRD_PARTY_NOTICES.md).
