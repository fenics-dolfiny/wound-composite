# Run a case from Python and transfer bushing loads

Use a script to [advance one step at a time](#run-a-case-from-a-script)
or [write histories and fields](#write-histories-and-fields).
For an assembly, choose how to use the bushing loads.

| Task                                        | Method                                                        |
| ------------------------------------------- | ------------------------------------------------------------- |
| Inspect forces and moments in your own loop | [Record each accepted step](#read-loads-at-each-step)         |
| Apply loads to a core as IMPPY advances     | [Pass a callback to `transfer`](#send-loads-to-the-core-live) |
| Run the core later or change its time grid  | [Replay a saved history](#replay-a-saved-history)             |

The coupling is one way. The core response does not affect IMPPY.

## Run a case from a script

After [installation](../installation.md), save this script as `run_case.py`
at the checkout root. Call `prepare_native_runtime` before importing
NumPy, DOLFINx or MPI.

```python
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from imppy.config import ConfigInput, build_config
from imppy.mpi.execution import prepare_native_runtime

standard, advanced = sys.argv[1:]
inputs = ConfigInput.load(standard, advanced_json=advanced)
prepare_native_runtime(inputs.parallel)
cfg = build_config(inputs=inputs)

import mpi4py

mpi4py.rc.thread_level = "funneled"
from mpi4py import MPI

from imppy.geometry.generate import generate_impact_mesh
from imppy.geometry.mesh import GmshMesh
from imppy.reporting.output import reached_target_time
from imppy.solver import ExplicitSolver


def run(solver):
    end = solver.cfg.time.t_end
    while not reached_target_time(solver.time, end):
        solver.advance(end)
    solver.finish()
    state = solver.observation()
    print(state["step"], state["time"], state["kinetic_energy_half_step"])


if MPI.COMM_WORLD.size != 1 or cfg.parallel.use_mpi:
    raise ValueError("This example needs a serial case and one process")

with TemporaryDirectory() as folder:
    path = Path(folder) / "case.msh"
    generate_impact_mesh(cfg, path)
    with GmshMesh.read(path, comm=MPI.COMM_WORLD, cfg=cfg) as mesh:
        run(ExplicitSolver(cfg, mesh, fixed_boundary=cfg.clamped_boundaries))
```

Set the BLAS thread limits before starting Python. Keep them for the
remaining examples in this shell.

```sh
export BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B run_case.py demo/imppy/gmsh_dolfiny/plate_projectile.json \
  demo/imppy/gmsh_dolfiny/plate_projectile.advanced.json
```

The last line reports 9 steps, `1e-07` seconds and the kinetic energy in joules.
Each `advance(end)` takes one step toward the absolute end time.
`finish()` closes the work balance without advancing time.

To inspect each accepted step, call `solver.observation()` immediately
after `advance` returns. Displacement is at the endpoint, velocity at
the half step and contact at `contact_sample_time`.

## Write histories and fields

The script above discards the temporary mesh. The
[complete example](../../demo/imppy/gmsh_dolfiny/contact_api.py)
writes history and VTKHDF files and supports MPI.

```sh
BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B demo/imppy/gmsh_dolfiny/contact_api.py --output results/api
```

Use a new directory visible to every rank. In serial, omit `--output` to
use a temporary directory and print its path. The example installs no signal
handlers. Use the [command-line driver](running.md) for terminal
`run_status.json` assessments. See [solver state and error handling](configuration_reference.md#python-api-and-execution-flow)
for the API details.

## Read loads at each step

The small plate has no bushings. Switch to a serial assembly and replace
only `run` in the first script. This loop prints the first bushing's force
and moment for each interval.

```python
def run(solver):
    from imppy.coupling import BushingLoads

    recorder = BushingLoads(solver)
    end = solver.cfg.time.t_end
    while not reached_target_time(solver.time, end):
        solver.advance(end)
        load = recorder.record()
        print(load.lower, load.upper, load.force[0], load.moment[0])
    solver.finish()
```

Try the [four-bushing example](../../demo/imppy/assembly_b32/config_four_flange_33mm.json)
with its [advanced file](../../demo/imppy/assembly_b32/config_four_flange_33mm.advanced.json).
This short check needs two CPU slots and stops after the first step,
when the loads are still zero.

```sh
pair=demo/imppy/assembly_b32/config_four_flange_33mm
IMPY_USE_CPP=1 IMPY_THREADS=2 IMPY_TEND=1e-8 \
  python -B run_case.py "$pair.json" "$pair.advanced.json"
```

Create the recorder before stepping. Call `record()` once after **every
accepted step**. It stores a `LoadIncrement` and returns it. A failed
advance supplies no new load. Filter intervals only after recording.

- **Force and moment.** `load.force` (N) and `load.moment` (N m) have one
  three-component row per bushing in `geometry.assembly.centers` order.
  Moments refer to current centres of mass. Use `load.moment_about(points)`
  for fixed reference points in the source frame.
- **Time.** `load.time` is the step start. Mean loads act between velocity
  samples over `[load.lower, load.upper]`. The first interval runs from
  zero to the first half step. Later intervals span half of each adjacent
  step. Multiplying force by this duration gives `load.impulse`.
- **Removal.** Check `load.removed_mass` before assuming intact bushings.
  [Retained inertia](output.md#bushing-load-file) can include detached material.

## Send loads to the core live

Replace `run` again and use the [same assembly command](#read-loads-at-each-step).
The [transfer helper](../../demo/coupling/live_loads.py) advances the solver,
records each step, calls `consume` and finishes the run. Here `consume`
prints the peak force and moment on a 4 × 4 layout. Put your core solve
inside this callback.

```python
def run(solver):
    import numpy as np
    from demo.coupling.live_loads import transfer
    from wound_composite.core.layout.templates import sandwich

    layout = sandwich(
        n=np.array([4, 4]),
        spacing=np.array([0.07, 0.07]),
        height=0.033,
        radius=0.004,
        connectivity_radius=0.071,
    )
    shift = np.array([0.105, 0.105, -0.0205])

    def consume(load, force, moment):
        if np.any(load.removed_mass > 0) or np.any(load.mass == 0):
            raise ValueError("This receiver assumes intact bushings")
        f = force.x.array.reshape(-1, 3)
        m = moment.x.array.reshape(-1, 3)
        peak_force = np.linalg.norm(f, axis=1).max()
        peak_moment = np.linalg.norm(m, axis=1).max()
        print(load.lower, load.upper, peak_force, peak_moment)

    recorder = transfer(solver, layout, shift, consume)
    print("Recorded intervals =", len(recorder.records))
```

The axes must be parallel. Here `x_core = x_source + shift` maps the four
bushings onto the inner vertices. In metres, the first nominal centre
maps from `(0.035, 0.035, 0.0205)` to `(0.140, 0.140, 0)`. Each shifted reference
centre of mass must match one distinct vertex within 1 mm. The helper
transfers the moment **about that vertex**, including the force's lever arm.

Use the two DOLFINx vector P1 fields inside `consume`. Their storage is
reused on the next step. Copy `force.x.array` and `moment.x.array` if you
keep their values. Field rows follow the function space's degree-of-freedom
order, while `load` follows bushing order.

In an [MPI application](running.md#mpi-execution), all IMPPY ranks
call `transfer` together. Only rank zero calls `consume` on the serial
core layout. Keep IMPPY collective calls such as `solver.observation()`
outside the callback to avoid a deadlock. If you own the loop, call
`advance`, `record`, `finish` and any `write` on all ranks in the same order.

## Replay a saved history

With the driver, add `--bushing-loads` to an assembly run to write
`bushing_loads.npz` in the output directory. In either script, indent the
following call inside `run`, after `finish()` or `transfer()` succeeds.

```python
recorder.write(
    "bushing_loads.npz",
    metadata={"status": "completed", "accepted_steps": solver.step},
)
```

Use [`imppy.loads.BushingLoads.read`](output.md#bushing-load-file) to open
the file and `resample` to average loads on the receiving time grid.
Cover the entire recorded interval to preserve the impulses.

Try the [file example](../../demo/coupling/core_from_loads.py) with a
synthetic pulse. It writes the fields without solving the core. Open `results/core-loads/core_loads.bp` in ParaView.

```sh
python -B -P demo/coupling/core_from_loads.py --output results/core-loads
```

To replay your file on this layout, add `--loads bushing_loads.npz` and
choose a fresh output directory. The demo requires intact bushings.
It reads the nominal centre height from `metadata["bushing_centres"]`.
If matching fails, check the units, origin and height of both models.
