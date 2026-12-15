# Run IMPPY

After [installation](../installation.md#build-and-check-imppy), run commands from
the checkout root inside the container. Start with a [serial run](#run-a-case),
then use [MPI](#mpi-execution) or [Slurm](#running-on-a-cluster) if needed.
To control each step from a script, see the [Python API](python_api.md).

## Run a case

The small example uses one CPU and the Python kernels. Give the driver both
input files and a **new output directory**.

```sh
python -B -m imppy \
  --config demo/imppy/gmsh_dolfiny/plate_projectile.json \
  --advanced-config demo/imppy/gmsh_dolfiny/plate_projectile.advanced.json \
  --output results/serial
python -B -m imppy.tools.inspect_run results/serial
```

With the supplied inputs, expect exit code 0 and `COMPLETED` after nine steps.
The inspector shows the status and last observation. Open `results/serial/`
to explore the results.

- Read `run_status.json` for the [numerical checks](output.md#reading-a-result)
  and `run_setup.json` for the resolved settings.
- Follow the response in `impact_monitor.txt` or `history.jsonl`.
- Open `impact.vtkhdf` in ParaView to inspect the fields.

### Run your own case

Use an [example pair](../../demo/imppy/README.md) or
[copy and check the templates](configuration_reference.md#prepare-an-input).
Replace the two paths above and change the output directory.
Use `python -B -m imppy --help` for all driver options.

For native serial runs, set `execution.threads` within your CPU allocation.
The driver keeps BLIS, OpenBLAS and MKL at one thread.
For assemblies with free bushing nodes, add `--bushing-loads` to
[save loads for the core](python_api.md#replay-a-saved-history).

## MPI execution

MPI needs the native modules and **at least three ranks**. Rank zero
coordinates the run. Each other rank must own at least one volume cell.
The following command overrides the small example's serial settings.
Launch it inside the container with three available cores.

```sh
IMPY_USE_MPI=1 IMPY_USE_CPP=1 \
  mpirun -n 3 --map-by core:HWTCPUS --bind-to hwthread --nooversubscribe \
  python -B -m imppy \
  --config demo/imppy/gmsh_dolfiny/plate_projectile.json \
  --advanced-config demo/imppy/gmsh_dolfiny/plate_projectile.advanced.json \
  --output results/mpi
```

### Place the ranks

Reserve one physical core per rank. On Slurm, request
`--hint=nomultithread`. The command above binds each rank to one logical
CPU. Use `--display bindings` with `mpirun` to see the mapping and
`lstopo`, if installed, to inspect the hardware.

On shared nodes, Open MPI inside Apptainer may see CPUs outside the
allocation. Check before launching. Each rank should report a different
CPU within the first command's allowed set.

```sh
grep Cpus_allowed_list /proc/self/status
mpirun -n 3 --map-by core:HWTCPUS --bind-to hwthread --nooversubscribe \
  grep Cpus_allowed_list /proc/self/status
```

If binding fails, use your site's launcher or set `PE_LIST` to three
comma-separated hwloc processing-unit indices on separate allocated cores.
These indices can differ from Linux CPU numbers. Verify the printed CPU
sets before using this launcher for tests.

```sh
launcher="mpirun -n 3 --map-by pe-list=${PE_LIST:?}:ordered:HWTCPUS --bind-to hwthread --nooversubscribe"
$launcher grep Cpus_allowed_list /proc/self/status
make check-install-mpi MPIRUN="$launcher"
```

### Core lending

A waiting rank can lend its CPU to a rank doing contact or material work.
The driver uses one computational thread per rank and defaults to passive
waiting under MPI. Lending checks for distinct logical CPUs. Only the
scheduler or the hardware mapping can confirm separate physical cores.

Check the [lending settings](configuration_reference.md#reply-teams-and-core-lending) before
using a lending example. If lending is unavailable, set both
`parallel.lending.contact` and `parallel.lending.constitutive` to `"off"`.
With the one-CPU binding above, use `parallel.contact.reply_threads=1`
in that case. Extra threads can slow a small contact patch.

## Running on a cluster

Save this script as `run.sh` in the checkout root. Set the account,
partition, QoS, time and modules for your site. Submit it with
`sbatch run.sh` from that directory.

The job needs `imppy-dev.sif` and native modules at the paths used during
installation. Set `run_root` to writable storage visible to the job.
If the output path appears read-only in the container, check that
`--bind` includes that directory.

```sh
#!/bin/bash -l
#SBATCH --job-name=imppy-run
#SBATCH --nodes=1
#SBATCH --ntasks=3
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=00:10:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
run_root="$PWD/results"
mkdir -p "$run_root"
apptainer exec --cleanenv --bind "$run_root" --env PYTHONNOUSERSITE=1 \
  --env IMPY_USE_MPI=1 --env IMPY_USE_CPP=1 imppy-dev.sif \
  mpirun -n "$SLURM_NTASKS" --map-by core:HWTCPUS --bind-to hwthread --nooversubscribe \
  python -B -m imppy \
  --config demo/imppy/gmsh_dolfiny/plate_projectile.json \
  --advanced-config demo/imppy/gmsh_dolfiny/plate_projectile.advanced.json \
  --wall-limit 480 --output "$run_root/run-$SLURM_JOB_ID"
```

Use [verified rank placement](#place-the-ranks) on shared nodes. If the
launcher cannot respect the allocation, use the site's supported launcher
or request an exclusive node. For a build job, see
[Slurm installation checks](../development.md#build-and-test-on-slurm).

## Time limits and stops

Set `--wall-limit` in seconds below the scheduler limit. The script allows
eight minutes of driver time in a ten-minute job. Leave enough time for
container startup, the last step and closing files. The driver counts
initialization and meshing and checks the limit before each step.

During stepping, SIGTERM can also request a coordinated stop if it reaches
the solver. A scheduler may signal only the shell or launcher. Ctrl-C does
not coordinate the ranks. Prefer `--wall-limit` in batch jobs. Stopped runs
must start again from the beginning. See [stops and signals](output.md#stops-and-signals)
for exit codes and saved state.
