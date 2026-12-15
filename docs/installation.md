# Install and run

<a id="installation-and-execution"></a>

One installation provides `wound_composite` for core layouts and meshes
and `imppy` for explicit dynamics. Both use the Linux reference image
`dolfiny/dolfiny:nightly`, which supplies Python, DOLFINx, DOLFINy, Gmsh,
PETSc, Open MPI and the compilers.

[Prepare the container](#prepare-the-container) and [install the packages](#build-and-check).
Then choose the checks you need.

- **Core only.** [Render a core layout](#check-the-core). You can skip
  the IMPPY extras and native build.
- **IMPPY.** Include the extras when preparing the container, then
  [build and check IMPPY](#build-and-check-imppy) and [run a case](#run-a-case).
- **Both test suites.** Include the extras and run the [joint checks](#joint-checks).

## Before you start

<a id="choose-your-platform"></a>

You need:

- Linux x86-64 or ARM64 with Docker or Apptainer. See
  [platform coverage](#execution-availability) for MPI support.
- A checkout containing `wound_composite/` and `imppy/`.
- On a scheduled cluster, a compute allocation for image preparation,
  builds and tests.

Start Docker or Apptainer from the checkout root on the host. Run Python
and Make in that same directory inside the container.

## Prepare the container

IMPPY adds the following dependencies to the reference image:

- `libgmp-dev`, the shared GMP development files for exact arithmetic;
- `python3-h5py` and `python3-h5py-mpi`, Ubuntu's h5py built against the
  image's MPI HDF5. Never install `python3-h5py-serial` or a pip h5py
  wheel: either would load a second HDF5 library beside DOLFINx's;
- `pybind11` 3.0.3 or later and `threadpoolctl`, from pip.

Docker, Apptainer, CI and the development container share
[the dependency installer](../container/install-imppy.sh).

### With Docker

Start the reference image with the checkout mounted.

```sh
docker run --rm -it -v "$PWD":/work -w /work dolfiny/dolfiny:nightly
```

For IMPPY, install the extras as root at the container prompt.

```sh
sh container/install-imppy.sh
```

Repeat this step when starting a new container from the reference image.

### With Apptainer

On a cluster, build the image inside a compute allocation. The
[image definition](../container/imppy-dev.def) includes the IMPPY extras.

```sh
apptainer build --fakeroot imppy-dev.sif container/imppy-dev.def
```

Start a shell in the mounted checkout. For core-only work, you can
replace `imppy-dev.sif` with a local copy of the base image.

```sh
apptainer exec --cleanenv --env PYTHONNOUSERSITE=1 imppy-dev.sif bash --norc
```

In the container, create a writable environment once. Activate it with
the second command in each new shell.

```sh
make venv
. venv/bin/activate
```

`--cleanenv` keeps the host's Python, compiler and library settings out of
the container. `PYTHONNOUSERSITE=1` keeps packages from `~/.local` out of the
image's Python environment, which sees user site-packages otherwise.

**Do not unset `PYTHONPATH` or `LD_LIBRARY_PATH` inside the image**: the
image locates DOLFINx through them.

`make venv` creates `venv/` in the checkout and reuses the image's Python
packages, including pip and the MPI libraries. It refuses to overwrite an
existing directory. Use `python -m pip` inside the activated environment.
Recreate it if you move the checkout or change the image.

The reference image follows `nightly`. Rebuild `imppy-dev.sif` when you want
to pick up a newer image, and run the checks again afterwards.

## Build and check

Install both Python packages in editable mode.

```sh
make install
```

### Check the core

Render the [core example](../demo/core/visualise_pyvista.py) without a
graphical display. It writes `demo/core/triad.pdf`.

```sh
CI=1 python -B -P demo/core/visualise_pyvista.py
```

To run the core tests, set the worker count to fit your allocation.

```sh
python -m pip install --group test
PYTEST_XDIST_AUTO_NUM_WORKERS=2 make test-core
```

### Build and check IMPPY

`make native` builds IMPPY's three extensions for the active interpreter.
For an IMPPY checkout-only run inside a read-only image, you can skip
`make install` and launch Python from the repository root.

The reference image includes pytest for the installation and feature
checks. If your image lacks it, run `python -m pip install --group test`
in a writable environment first.

```sh
make native
make check-native
make check-install
make check-features
```

If you have three logical CPUs (task slots) available, also run the MPI
checks:

```sh
make check-install-mpi
make check-features-mpi
make check-lending
```

These targets start the MPI launcher themselves, so do not wrap them in
another `srun` or `mpirun`. Run both the serial and the MPI checks: they
exercise different code paths and skip different tests. The
[Makefile](../Makefile) shows each target's command and environment.

| Target                                 | What it checks                                                                                             | A pass looks like                                                                          |
| -------------------------------------- | ---------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| `check-native`                         | That each of the three native modules matches its sources, loads, and passes its runtime arithmetic checks | `Native installation complete: modules admitted with matching sources and runtime checks.` |
| `check-install`                        | Dependencies, native loading, a translating mixed-cell solid and VTKHDF readback                           | `2 passed, 1 skipped` in pytest's final summary                                            |
| `check-install-mpi`                    | The same case on three ranks, plus agreement on startup failures and MPI resource checks                   | All ranks finish with no failures. Cases for other MPI versions or serial execution skip.  |
| `check-features`, `check-features-mpi` | Selected material, contact, control, removal and failure paths                                             | Passed and skipped counts with no failures; the skips depend on the mode                   |
| `check-lending`                        | Contact and constitutive core lending and delay reports on three ranks, one pinned logical CPU each        | Both lending tests and the delay checks pass on each Linux rank.                           |

A successful target exits with code zero. A traceback, a missing final summary
or a nonzero exit code means failure.

> **What the checks cover.** Together with the first example, they verify
> that the installation works. They do not cover every combination of
> options, and they say nothing about physical accuracy or throughput.

### Joint checks

Use a writable Python environment. In Apptainer, activate the
[checkout environment](#with-apptainer) first.

```sh
python -m pip install --group test --group check
export PYTEST_XDIST_AUTO_NUM_WORKERS=4
make coverage COVERAGE_REPORT=coverage.md
```

Set the worker count to the CPUs available to your job. The MPI portion
requires three distinct logical CPUs. The coverage target installs both
packages, builds the native modules, runs the joint serial suite, then runs
MPI installation, feature and lending checks. It appends the combined
report to the file. Python statement coverage must reach 95% overall,
95% for `imppy` and 90% for `wound_composite`. See
[test selection](../test/imppy/README.md) for individual suites.

- [Core tests](#check-the-core) need no native build.
- `make test` runs the joint serial suite. `make test-mpi` runs the MPI checks.
- `make check` runs Gitleaks, Bandit and mypy. Install the `gitleaks`
  executable first, for example with `apt-get install -y gitleaks` as root
  after refreshing the package index.
- `make format` checks Prettier, typos and Ruff. With Node.js, npm and uv
  installed, run `npm install prettier prettier-plugin-toml` and
  `uv sync --group format` first.

### Check the native threads

One optional check exercises the native OpenMP loops. Run it **outside MPI**,
here with four allowed CPUs:

```sh
make check-native-threads THREADS=4
```

Choose a thread count between two and the number of allowed CPUs, and skip
the check in a one-CPU allocation. It runs each native module at one thread
and at the requested count and compares the results. Every entry in the JSON
`checks` list must show `"passed": true`.

The installation and feature checks use a single native thread, so they do not
replace this one. It is also not a scaling benchmark.

### Build options and source updates

The three native modules, called _families_ by the build tool, are `contact`,
`constitutive` and `regncontrol` (time integration, distortion control and
hourglass control). `NATIVE_ARGS` passes options to the build tool.

**Rebuild one family.** Pass `--domain`, and repeat it to select several.
`--jobs` sets the compiler parallelism:

```sh
make native NATIVE_ARGS="--domain contact --jobs 3"
```

Reserve enough CPUs for the jobs you request. Without `--jobs`, the installer
uses `CMAKE_BUILD_PARALLEL_LEVEL`, then `SLURM_CPUS_PER_TASK`, and otherwise at
most four CPUs within the process affinity.
The domain build scripts under `imppy/tools/` follow this order unless
you supply an explicit job count through `IMPY_BUILD_JOBS`.

**Generator and build type.** The first build and `--fresh` use Ninja
unless you set `CMAKE_GENERATOR`. Incremental builds keep the cached
generator. The default build type is `Release`.
`NATIVE_ARGS="--build-type RelWithDebInfo"` keeps the optimized code, adds
debugging symbols and uses the same floating-point mode.

**Inspect a build.** Each family's `build_manifest.json` records its compiler
and its CPU-target flags. To inspect a built module:

```sh
python -B -m imppy.tools.native_build_policy contact
```

Opaque `@response-file` options are refused, because their contents cannot be
checked from the recorded command. Configure explicit compiler and linker
flags instead.

**After updating the sources.** Run `make check-native` and rebuild every
family it reports as stale. The fingerprints include selected Python reference
files, so even a comment edit in one of them can require a rebuild. Keep
Python assertions enabled: the installer rejects `-O`, `-OO` and a nonzero
`PYTHONOPTIMIZE`.

**After changing the image.** Binaries and build caches from another image,
toolchain or architecture are not portable. Run `make check-native`, and
rebuild with `NATIVE_ARGS=--fresh` if it reports a mismatch.

## Run a case

An IMPPY run needs both input files and a new output directory.
Start with the small example, which runs in serial:

```sh
python -B -m imppy \
  --config demo/imppy/gmsh_dolfiny/plate_projectile.json \
  --advanced-config demo/imppy/gmsh_dolfiny/plate_projectile.advanced.json \
  --output results/serial
python -B -m imppy.tools.inspect_run results/serial
```

The example is deliberately tiny: a plate 1 mm thick, struck at 100 m/s and
followed for 0.1 µs. A good run exits with code zero and leaves in `results/serial`:

- `run_status.json` with the status `COMPLETED`, and `run_setup.json` with
  the resolved setup;
- the histories `impact_monitor.txt` and `history.jsonl`;
- a complete field file, `impact.vtkhdf`.

The second command prints a summary of the status and the last observation.
[Reading a result](imppy/output.md#reading-a-result) explains what to check next.

For an assembly, add `--bushing-loads` to record impulses and motion
for [one-way transfer to the core](imppy/output.md#bushing-load-file).
This option requires free bushing nodes.

### Run your own case

Copy `demo/imppy/config.template.json` and `demo/imppy/config.advanced.template.json`, or start
from an [example pair](../demo/imppy/README.md). Before you spend time on a
mesh, let IMPPY resolve and check the pair:

```sh
python -B -m imppy.tools.dump_config \
  --config case.json --advanced-config case.advanced.json
```

The dump shows the resolved configuration under internal names, with derived
values. It is for inspection only: it is neither an input file nor a restart
file. The [configuration reference](imppy/configuration_reference.md) explains the
inputs, and [choosing a model path](imppy/configuration_reference.md#choosing-a-model-path)
explains the main numerical decisions.

In a serial run, `execution.threads` sets the number of native OpenMP threads
and must fit the allowed CPU count. The driver keeps BLIS, OpenBLAS and MKL at
one thread.

### Python library use

To control the time loop or transfer loads to another model, see
[Run a case from Python and transfer bushing loads](imppy/python_api.md). The
[API example](../demo/imppy/gmsh_dolfiny/contact_api.py) reads the input pair,
generates the mesh, advances the accepted states and closes its history and
VTKHDF writers:

```sh
BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B demo/imppy/gmsh_dolfiny/contact_api.py --output results/api
```

Use a new directory here too. Without `--output`, a serial run writes to a
new temporary directory and prints its path when it completes. Two things
differ from the command-line driver: this example writes no terminal
`run_status.json` assessments, and it installs no signal handlers.

When you use the API without the driver, set `BLIS_NUM_THREADS=1`,
`OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1` before importing numerical
packages. [Python API and execution flow](imppy/configuration_reference.md#python-api-and-execution-flow)
describes the array layouts and what the solver guarantees on a step or a
failure.

## MPI execution

An MPI run needs the native kernels and at least three ranks. Rank zero
coordinates and owns no cells; each other rank must own at least one volume
cell.

Start the MPI launcher inside the container, so that every rank runs in the
same environment. The small example selects serial Python by default, so the
command below switches on both MPI and the native kernels through environment
overrides. With three available cores:

```sh
IMPY_USE_MPI=1 IMPY_USE_CPP=1 \
  mpirun -n 3 --map-by core:HWTCPUS --bind-to hwthread --nooversubscribe \
  python -B -m imppy \
  --config demo/imppy/gmsh_dolfiny/plate_projectile.json \
  --advanced-config demo/imppy/gmsh_dolfiny/plate_projectile.advanced.json \
  --output results/mpi
```

### Place the ranks

The driver defaults to one OpenMP thread per rank and to passive waiting.
Give each rank its own CPU, and size the rank count to the allocation rather
than oversubscribing it.

- Reserve one physical core per rank. On Slurm, add `--hint=nomultithread`.
- To inspect rank placement, add `--display bindings` to the launcher.
  `lstopo`, if installed, shows the machine's topology.
- Core lending checks that ranks sit on distinct **logical CPUs**. It cannot
  verify that those CPUs are on different physical cores.

On a shared Slurm node, Open MPI inside Apptainer may see the whole machine.
Check the binding before running tests. Each rank must show a different
CPU within the job's allowed set.

```sh
grep Cpus_allowed_list /proc/self/status
mpirun -n 3 --map-by core:HWTCPUS --bind-to hwthread --nooversubscribe \
  grep Cpus_allowed_list /proc/self/status
```

If automatic binding fails, use the site's launcher or specify three
allocated hwloc processing units on separate cores. Set `PE_LIST` to their
comma-separated logical indices. These can differ from Linux CPU numbers.
Verify the mapping before using it for the joint checks.

```sh
launcher="mpirun -n 3 --map-by pe-list=${PE_LIST:?}:ordered:HWTCPUS --bind-to hwthread --nooversubscribe"
$launcher grep Cpus_allowed_list /proc/self/status
make coverage MPIRUN="$launcher"
```

### Core lending

With core lending, a rank that is waiting lets a busy rank run part of its
contact or material work on the waiting rank's CPU. The reply teams borrow
CPUs from waiting ranks, so lending needs no extra allocated CPUs. The impact
and mini-assembly example pairs enable it.

Lending requires:

- Native MPI, at most 256 ranks per node, each rank bound to exactly one
  distinct logical CPU.
- Contact reply teams of 2–256 threads, the protocol's participant capacity,
  and positive `parallel.lending.min_request_bytes`.
- Passive OpenMP waiting; an exported `OMP_WAIT_POLICY` must be `PASSIVE`.
- `GOMP_SPINCOUNT` unset or zero, and `IMPY_CONTACT_REPLY_POOL` unset.

If lending is unavailable, set both lending controls to `"off"` and choose
an ordinary reply-team size that fits the node's available CPU capacity.
Larger teams need enough contact-patch work to offset coordination costs;
more threads can slow a small patch. The complete settings are under
[`parallel`](imppy/configuration_reference.md#parallel).

<a id="execution-availability"></a>

Linux x86-64 and ARM64 have passed serial and native OpenMP checks.
ARM64 checks its own floating-point control register and uses scalar
batched SVD and eigensolvers. Three-rank MPI and core lending have been
verified on a Linux x86-64 cluster, along with the isolated coarse-solver
worker and VTKHDF output. ARM64 MPI remains unverified.

## Running on a cluster

The two Slurm scripts below are one-node recipes for Apptainer. Save each in
the checkout root and submit it from there. Add the account, partition, QoS
and module directives your site requires (for example
`module load tools/Apptainer` after `set -euo pipefail`). The `-l` in the
first line starts a login shell, which makes site modules available in the job.

The recipes use a whole node. On shared nodes, verify that Open MPI sees
the job's CPU set and binds each rank to a different allowed logical CPU.
If it sees the whole host, binding outside the allocation can abort the run.
Use the site's supported launcher or request an exclusive node.

### Install and check

<a id="example-slurm-allocation"></a>

Replace `<limit>` with a wall time in `HH:MM:SS` format and the image path
with your `imppy-dev.sif`.

```sh
#!/bin/bash -l
#SBATCH --job-name=imppy-check
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=<limit>
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
run() { apptainer exec --cleanenv --env PYTHONNOUSERSITE=1 /path/to/imppy-dev.sif "$@"; }
run make native NATIVE_ARGS="--jobs 8"
run make check-native
run make check-install
run make check-install-mpi
run make check-features
run make check-features-mpi
run make check-lending
```

Building the image needs network access, or an image cache populated in
advance. If the compute nodes have no network, build once on a networked
node where that is permitted, then build the native modules and run the
checks inside the allocation.

### Run a simulation

<a id="slurm-simulation"></a>

Choose a rank count `<N>` of at least three that fits the node. Set `<limit>`
in `HH:MM:SS`, `<seconds>` in wall-clock seconds and `run_root` to your
results path. The container sees only the submit directory, your home
directory and the paths you bind, so the script creates `run_root` and binds
it. `--wall-limit` asks the run to stop cleanly before the
scheduler kills it: leave enough time after it for one step to finish and the
output to close.

```sh
#!/bin/bash -l
#SBATCH --job-name=imppy-run
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=<limit>
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
run_root=/path/to/results
wall_limit=<seconds>
mkdir -p "$run_root"
apptainer exec --cleanenv --bind "$run_root" --env PYTHONNOUSERSITE=1 --env OMP_WAIT_POLICY=PASSIVE \
  /path/to/imppy-dev.sif \
  mpirun -n <N> --map-by core:HWTCPUS --bind-to hwthread --nooversubscribe \
  python -B -m imppy \
  --config demo/imppy/impact854_20us/al2024_t3.json \
  --advanced-config demo/imppy/impact854_20us/al2024_t3.advanced.json \
  --wall-limit "$wall_limit" \
  --output "$run_root/al2024_t3-$SLURM_JOB_ID"
```

## Time limits and stops

A run that is killed mid-step can leave incomplete output. IMPPY offers two
ways to stop at a step boundary instead, with every rank stopping together and
the output closed. Neither makes a restart possible: a stopped run starts
again from the beginning.

**`--wall-limit SECONDS`** is the reliable way, and the one to use in batch
jobs. The clock starts with the driver, so it includes imports, meshing and
setup. Once the limit has passed, the run stops before its next step. Reserve
time after the limit for one step and for closing the output.

**SIGTERM** requests the same coordinated stop while the run is stepping.
Ctrl-C does not. Whether SIGTERM reaches the solver depends on the launch
chain: a scheduler may signal only the batch shell, and the container runtime
and an MPI launcher sit between it and the ranks. Use `--wall-limit` in batch
jobs.

[Stops and signals](imppy/output.md#stops-and-signals) lists what each kind of stop
leaves in the status record.

## Troubleshooting

<a id="installation-failures"></a>

| Symptom                                                                                     | Action                                                                                                                                                                                                                          |
| ------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pybind11`, `h5py` or `threadpoolctl` cannot be imported, or CMake does not find GMP        | Add the IMPPY extras to the container ([Prepare the container](#prepare-the-container)).                                                                                                                                        |
| `h5py` imports but has no `File`                                                            | Only `python3-h5py-mpi` is installed. Add `python3-h5py`, which provides the `h5py` module that loads it.                                                                                                                       |
| DOLFINx cannot be imported inside Apptainer                                                 | Do not unset `PYTHONPATH` or `LD_LIBRARY_PATH` inside the image. Use `--cleanenv` instead of clearing them by hand.                                                                                                             |
| A serial process stalls during `import dolfinx` with Open MPI                               | Try `OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,tcp python -c "import dolfinx"`. If it succeeds, use the same prefix for that serial command only. Keep the site settings for MPI runs.                                                 |
| A native source or artifact identity is stale                                               | Rebuild the named family in this checkout, then run `make check-native`.                                                                                                                                                        |
| The build fails after you changed the image, the compiler or the generator                  | Run `make native NATIVE_ARGS=--fresh` to reset the generated CMake settings.                                                                                                                                                    |
| CMake reports that the `CMakeCache.txt` directory differs from the one where it was created | The checkout was built under another absolute path, for example through a symbolic link such as `/scratch` and `/mnt/scratch`, or another container bind mount. Run `make native NATIVE_ARGS=--fresh`, and keep using one path. |
| Creating the output directory fails with `Read-only file system`                            | The output path is not visible inside the container. Bind it, for example `apptainer exec --bind /path/to/results ...`, as in [Run a simulation](#slurm-simulation).                                                            |
| MPI ranks abort with a signal as soon as they are bound                                     | On a cluster, run in a whole node ([Running on a cluster](#running-on-a-cluster)). Otherwise, check that the allocation has a distinct logical CPU per rank.                                                                    |
| Imports or MPI libraries resolve outside the container                                      | Remove the host's Python and library settings from the launch (`--cleanenv`), and set `PYTHONNOUSERSITE=1`.                                                                                                                     |

For a run that starts and then stops, see
[when a run stops](imppy/output.md#when-a-run-stops).
