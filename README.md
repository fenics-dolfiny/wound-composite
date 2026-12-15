# Wound-composite and IMPPY

The `wound_composite` distribution installs two Python packages. Use
[`wound_composite`](demo/core) for wound composite layouts and mesh
generation and [`imppy`](demo/imppy) for explicit solid dynamics.
Each package has its own examples and tests.

IMPPY is an explicit finite-element dynamics library for three-dimensional
solids under large deformation and rapid loading. It provides plasticity,
damage and removal, nodal frictional contact, distortion control, MPI execution
and VTKHDF visualization. Gmsh generates or reads the mesh; FEniCSx supplies
finite-element data. See the [theory](docs/imppy/theory.md) for formulations and limits.

## Install and run

The Linux reference image `dolfiny/dolfiny:nightly` supplies scientific
libraries outside the pip dependencies, including DOLFINx and PETSc.
Follow the [shared installation guide](docs/installation.md) to prepare
Docker or Apptainer for either package. In Apptainer, activate the
[checkout environment](docs/installation.md#with-apptainer).
Run the following commands at the checkout root inside the container.
On a cluster, use a compute allocation.

Install both packages and render the core example without a GUI.
This writes `demo/core/triad.pdf`.

```sh
make install
CI=1 python -B -P demo/core/visualise_pyvista.py
```

For IMPPY, build the native modules, check the installation and run the
small example. The reference image includes pytest for `make check-install`.

```sh
make native
make check-native
make check-install
python -B -m imppy \
  --config demo/imppy/gmsh_dolfiny/plate_projectile.json \
  --advanced-config demo/imppy/gmsh_dolfiny/plate_projectile.advanced.json \
  --output results/first-run
python -B -m imppy.tools.inspect_run results/first-run
```

`results/first-run` must be new. This small example should exit zero with
`COMPLETED`, a monitor, history and `impact.vtkhdf`.

## Transfer loads to the core

You can [run a case from a Python script](docs/imppy/python_api.md) and
[send bushing loads to a callback](docs/imppy/python_api.md#send-loads-to-the-core-live)
after each accepted step. To run the core later, add `--bushing-loads` to
an assembly run and [read the saved history](docs/imppy/output.md#bushing-load-file)
on the core's time grid. Both methods transfer loads one way.

To map four synthetic loads to a core layout, run

```sh
python -B -P demo/coupling/core_from_loads.py --output results/core-loads
```

## Development checks

Inside the prepared container, run these commands from the checkout root
with four logical CPUs available. The [installation guide](docs/installation.md#joint-checks)
covers read-only containers, dependencies and the individual targets.

```sh
python -m pip install --group test --group check
export PYTEST_XDIST_AUTO_NUM_WORKERS=4
make coverage
```

`make coverage` builds the native modules, runs both packages' serial tests
and then runs the three-rank MPI checks. Use `make test-core` for the
core alone, `make test` for the joint serial suite or `make test-mpi`
for MPI. Set the worker count to fit your allocation.

## Documentation

Start with the [core model examples](docs/core/README.md) or the
[IMPPY guide](docs/imppy/README.md).

| Need                                                           | Guide                                                                                |
| -------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| Install, check, launch serial/MPI or submit a batch job        | [Installation](docs/installation.md)                                                 |
| Find an option or check compatible combinations                | [Configuration index](docs/imppy/configuration_index.md)                             |
| Set up a case, choose its numerical treatment or supply a mesh | [Configuration reference](docs/imppy/configuration_reference.md)                     |
| Read results, assess checks, plot history or diagnose a stop   | [Output](docs/imppy/output.md)                                                       |
| Understand the equations and model assumptions                 | [Theory](docs/imppy/theory.md)                                                       |
| Run a script or couple a model during a simulation             | [Python API and live coupling](docs/imppy/python_api.md)                             |
| Check the solver and output lifecycle                          | [API reference](docs/imppy/configuration_reference.md#python-api-and-execution-flow) |

Start a new case from the [standard](demo/imppy/config.template.json) and
[advanced](demo/imppy/config.advanced.template.json) templates or an [example pair](demo/imppy/README.md).
Both input files are required. The driver also provides `--help`.

## License

Author: Camilo Andrés SUAREZ AFANADOR.
Copyright (C) 2026 University of Luxembourg, for IMPPY's first-party code.

IMPPY is licensed under `LGPL-3.0-or-later`; see [LICENSE](imppy/LICENSE) and
[COPYING](imppy/COPYING). Bundled components retain the notices in
[THIRD_PARTY_NOTICES.md](imppy/THIRD_PARTY_NOTICES.md).
