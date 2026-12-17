# Installation

<a id="install-and-run"></a><a id="installation-and-execution"></a>

One install provides both `wound_composite` and `imppy`. For **core layouts
and meshes**, use the base image and stop after the [core check](#check-the-core).
For **IMPPY simulations**, include the extra dependencies and
[build the native modules](#build-and-check-imppy).

## Before you start

<a id="choose-your-platform"></a>

Use Linux x86-64 or ARM64 with Docker or Apptainer. The base image
`dolfiny/dolfiny:nightly` provides Python, DOLFINx, DOLFINy, Gmsh, PETSc,
Open MPI and the compilers. A Python package install alone cannot supply
this environment.

Start in the checkout root, where `Makefile` and `pyproject.toml` live.
On a cluster, use a compute allocation for builds, Python and tests.

<a id="execution-availability"></a>

Check [platform coverage](development.md#platform-coverage) before planning MPI runs.

## Prepare the container

Choose **one** route. The [development container](../.devcontainer.json)
already installs the dependencies, both packages and native modules.

### With Docker

On the host, mount the checkout at `/work`.

```sh
docker run --rm -it -v "$PWD":/work -w /work dolfiny/dolfiny:nightly
```

For IMPPY, run the [dependency installer](../container/install-imppy.sh)
as root inside each new container. Skip this step for core-only work.

```sh
sh container/install-imppy.sh
```

Continue to [Build and check](#build-and-check) in this shell.

### With Apptainer

Build the [image](../container/imppy-dev.def) once on the host. It includes
the IMPPY dependencies. Core-only users can use an existing base image
instead. Building downloads system and Python packages.

```sh
apptainer build --fakeroot imppy-dev.sif container/imppy-dev.def
```

Open a shell in the mounted checkout. Repeat this command for each session.

```sh
apptainer exec --cleanenv --env PYTHONNOUSERSITE=1 imppy-dev.sif bash --norc
```

Inside the container, run `make venv` **once** to create a writable environment
that shares the image's scientific libraries. Run the activation line in
**every** new shell.

```sh
make venv
. venv/bin/activate
```

The launch flags exclude host settings and Python packages in `~/.local`.
Keep the image's `PYTHONPATH` and `LD_LIBRARY_PATH` intact. If you move the
checkout or update the nightly image, recreate the environment and repeat
the checks. `make venv` refuses to overwrite an existing `venv/`.

## Build and check

Inside the container, install both packages in editable mode. Changes to
Python files in this checkout take effect the next time you run them.

```sh
make install
```

### Check the core

Render a layout without opening a window. Check that
`demo/core/triad.pdf` shows three connected bushings.

```sh
CI=1 python -B -P demo/core/visualise_pyvista.py
```

For core-only work, continue to the [core examples](core/README.md).

### Build and check IMPPY

Build the three native modules for the active interpreter. If the image
lacks pytest, run `python -m pip install --group test` first.

```sh
make native
make check-native
make check-install
```

The native check should accept all three modules. The serial installation
test checks translation and reads back the visualization file. Expect
`2 passed, 1 skipped`. For MPI, also [check rank placement](imppy/running.md#place-the-ranks)
and run `make check-install-mpi` with three CPU slots.

## Next steps

- <a id="run-a-case"></a><a id="run-your-own-case"></a><a id="python-library-use"></a>Run [a case from the command line](imppy/running.md) or [a Python script with live coupling](imppy/python_api.md).
- <a id="mpi-execution"></a><a id="place-the-ranks"></a><a id="core-lending"></a>Check [MPI placement and core lending](imppy/running.md#place-the-ranks).
- <a id="running-on-a-cluster"></a><a id="run-a-simulation"></a><a id="slurm-simulation"></a><a id="time-limits-and-stops"></a>Submit a [Slurm simulation](imppy/running.md#running-on-a-cluster) and set a wall limit.
- <a id="joint-checks"></a><a id="check-the-native-threads"></a><a id="build-options-and-source-updates"></a><a id="install-and-check"></a><a id="example-slurm-allocation"></a>Choose [build options and tests](development.md) or [run checks on Slurm](development.md#build-and-test-on-slurm).

## Troubleshooting

<a id="installation-failures"></a>

| Symptom                                      | What to check                                                                                                                                                  |
| -------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Missing DOLFINx or wrong MPI libraries       | Start a clean container shell as above. Keep host Python packages out of it.                                                                                   |
| Missing GMP, pybind11, threadpoolctl or h5py | Recheck the [IMPPY dependencies](development.md#native-dependencies).                                                                                          |
| Stale module or mismatched CMake directory   | [Rebuild the affected modules](development.md#rebuild-after-changes) under the same absolute path.                                                             |
| Serial Python hangs on import                | Try `OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,tcp python -c "import dolfinx"`. If it works, prefix the affected serial command only. Keep the site settings for MPI. |

For a job that starts and then stops, see [IMPPY run status](imppy/output.md#when-a-run-stops).
