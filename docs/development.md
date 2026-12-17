# Build options and tests

Start in the checkout root inside the [prepared container](installation.md).
For a first installation, follow [Build and check](installation.md#build-and-check).
Use this page to [select tests](#joint-checks), [rebuild native modules](#rebuild-after-changes)
or [check an installation on Slurm](#build-and-test-on-slurm).

## Joint checks

Install the test tools in a writable environment. Set the pytest worker
count to fit your allocation. Without a limit, `pytest -n auto` can start
workers for the whole machine and exhaust the job's memory.

```sh
python -m pip install --group test
export PYTEST_XDIST_AUTO_NUM_WORKERS=4
```

Choose the [Makefile](../Makefile) target for your change.

| Target                                      | Scope                                                                      |
| ------------------------------------------- | -------------------------------------------------------------------------- |
| `make test-core`                            | Core tests and demos. No native build.                                     |
| `make test`                                 | Both serial suites, including IMPPY native builds.                         |
| `make test-mpi`                             | Three successive MPI jobs for installation, features and core lending.     |
| `make coverage COVERAGE_REPORT=coverage.md` | Both serial suites and the three MPI jobs, with Python statement coverage. |

Allow four logical CPUs for the full suite, including thread comparisons.
MPI needs three distinct CPU slots. The MPI targets launch their own ranks.
Use [rank placement](imppy/running.md#place-the-ranks) to check the binding
or override `MPIRUN` on a shared node.

Coverage combines the serial file and nine rank files into `.coverage`.
The target appends a Markdown report before checking the package minimums.
Required coverage is 95% overall, 95% for `imppy` and 90% for
`wound_composite`. See [IMPPY test selection](../test/imppy/README.md)
to run individual checks and interpret skips.

### Code checks

- **Types and security.** Install Gitleaks on `PATH` and run
  `python -m pip install --group check`, then `make check`. This runs
  Gitleaks, Bandit and mypy. With root access in the reference image,
  install Gitleaks with `apt-get update && apt-get install -y gitleaks`.
- **Formatting.** With Node.js, npm and uv available, run
  `npm install prettier prettier-plugin-toml` and `uv sync --group format`,
  then `make format` for Prettier, typos and Ruff.

## Native builds

### Native dependencies

The [installer](../container/install-imppy.sh) adds `libgmp-dev` for exact
arithmetic, pybind11 3.0.3 or later, threadpoolctl and h5py.
Keep the image's MPI HDF5 libraries consistent. Ubuntu's `python3-h5py`
provides the module that loads `python3-h5py-mpi`. Missing `h5py.File` can
indicate the first package is absent. Avoid `python3-h5py-serial` and pip
h5py wheels, which can load a second HDF5 library.

### Platform coverage

Serial and OpenMP checks have passed on Linux x86-64 and ARM64.
ARM64 checks its own floating-point control register and uses scalar
implementations for batched singular value and eigenvalue decompositions.
Three-rank MPI, core lending, the isolated coarse-solver worker and VTKHDF
output have been checked on Linux x86-64. ARM64 MPI remains unverified.

### Rebuild after changes

Use `make check-native` after source updates. It checks the three extensions
against their sources and runs arithmetic checks. Rebuild any stale module.
The source checks include selected Python files, even their comments.
Keep assertions enabled. The installer rejects `-O`, `-OO` and nonzero
`PYTHONOPTIMIZE`.

```sh
make native NATIVE_ARGS="--domain contact --jobs 3"
python -B -m imppy.tools.native_build_policy contact
```

The second command inspects the build, including compiler and CPU flags.
Each module has its own `build_manifest.json`.

- Repeat `--domain` for `contact`, `constitutive` or `regncontrol`
  (time integration, distortion and hourglass control). Omit it to build all three.
- Choose `--jobs` within the allocation. Otherwise the installer uses
  `CMAKE_BUILD_PARALLEL_LEVEL`, then `SLURM_CPUS_PER_TASK`, then up to
  four allowed CPUs. The shell build scripts also accept `IMPY_BUILD_JOBS`.
- Use `make native NATIVE_ARGS=--fresh` after changing the image, toolchain,
  architecture or checkout path. Keep a consistent absolute path for CMake,
  including bind mounts and symbolic links. New and fresh builds use Ninja
  unless `CMAKE_GENERATOR` is set. Incremental builds reuse the generator.
- `--build-type RelWithDebInfo` adds symbols to the default optimized
  `Release` configuration with the same floating-point policy. Pass compiler
  and linker options explicitly. The build cannot verify `@response-file` flags.

Run `make check-native` again after rebuilding.

### Check the native threads

Outside MPI, choose from two threads up to the number of allowed CPUs.
This check uses four CPUs.

```sh
make check-native-threads THREADS=4
```

Each module compares its one-thread result with the requested team.
Look for `"passed": true` in every entry in `checks`. The usual serial
installation and feature checks use a single thread.

## Build and test on Slurm

Save this script as `check.sh` in the checkout root. Adjust the time limit
and add the account, partition, QoS and modules your site requires.
Submit it with `sbatch check.sh` from that directory. It uses a whole node
with at least eight cores and a previously built
[Apptainer image](installation.md#with-apptainer).

```sh
#!/bin/bash -l
#SBATCH --job-name=imppy-check
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
run_check() { apptainer exec --cleanenv --env PYTHONNOUSERSITE=1 imppy-dev.sif "$@"; }
run_check make native NATIVE_ARGS="--jobs 8"
run_check make -j1 check-native check-install check-features
run_check make -j1 check-install-mpi check-features-mpi check-lending
```

These IMPPY checks run from the checkout using the image's pytest.
They need no editable install. See [running on a cluster](imppy/running.md#running-on-a-cluster)
for the simulation script.
