# Run a case from Python and transfer bushing loads

Use the Python API to inspect each accepted step or pass loads to another
model. Coupling is one way. The receiving model has no effect on IMPPY.

- [Run a case from a script](#run-a-case-from-a-script) to control the time loop.
- [Read loads at each step](#read-loads-at-each-step) to use the resultants in your own model.
- [Send loads to the core live](#send-loads-to-the-core-live) to receive nodal forces and moments in a callback.
- [Replay a saved history](#replay-a-saved-history) to run the receiver later or use a different time grid.

## Run a case from a script

After [installation](../installation.md), save this as `run_case.py` at the
checkout root. Pass the standard input first and its advanced partner second.
Keep `prepare_native_runtime` before imports of NumPy, DOLFINx or MPI.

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

Try the small serial case in the prepared environment.

```sh
export BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B run_case.py demo/imppy/gmsh_dolfiny/plate_projectile.json \
  demo/imppy/gmsh_dolfiny/plate_projectile.advanced.json
```

With these inputs, the last line reports 9 accepted steps, `1e-07` seconds
of simulated time and the kinetic energy in joules. Each `advance(end)`
takes **one step** toward the absolute end time. `finish()` closes the
work balance without advancing time.

To act after each step, call `solver.observation()` inside the loop just
after `advance` returns. Displacement is at the endpoint and velocity is
at the half step. The contact sample has its own `contact_sample_time`.

The script discards the temporary mesh on exit. For MPI, history and
visualization, use the [complete API example](../../demo/imppy/gmsh_dolfiny/contact_api.py).
See [execution and error handling](configuration_reference.md#python-api-and-execution-flow)
for details. Use the command-line driver for the final `run_status.json` assessments.

## Read loads at each step

The small plate above has no bushings. Switch to a **serial assembly**
and replace only `run` in the script. This function prints the first
bushing's force and moment for each interval.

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

For a short check of either bushing example, use two CPU slots, keep the
BLAS settings above and run the [four-bushing assembly](../../demo/imppy/assembly_b32/config_four_flange_33mm.json)
with its [advanced input](../../demo/imppy/assembly_b32/config_four_flange_33mm.advanced.json).
This stops after the first step, when the loads are still zero.

```sh
pair=demo/imppy/assembly_b32/config_four_flange_33mm
IMPY_USE_CPP=1 IMPY_THREADS=2 IMPY_TEND=1e-8 \
  python -B run_case.py "$pair.json" "$pair.advanced.json"
```

Create the recorder before stepping. Call `record()` once after **every**
accepted advance. It stores a `LoadIncrement` in memory and returns it.
Filter by time after recording. A failed advance has no new load.

- `load.force` (N) and `load.moment` (N m) have one three-component row per
  bushing in `geometry.assembly.centers` order. Moments refer to the current
  centres of mass. Use `load.moment_about(points)` for fixed points in the source frame.
- `load.time` is the step start. The mean loads act between velocity
  samples over `[load.lower, load.upper]`. Use `load.impulse` or multiply
  force by `load.upper - load.lower`. The first interval runs from zero
  to the first half step. Later intervals span half of each adjacent step.
- Check `load.removed_mass` before using the loads for intact bushings.
  [Retained inertia](output.md#bushing-load-file) can include detached material.

## Send loads to the core live

Replace `run` with this function and use the [same assembly command](#read-loads-at-each-step).
The [transfer helper](../../demo/coupling/live_loads.py) owns the time loop.
It calls `consume` after recording each step and closes the solver's work
balance at the end. Here the callback prints the largest force and moment
magnitudes on a 4 × 4 layout. Put your core calculation inside `consume`
to use the fields in a solve.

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

In an [MPI application](../installation.md#mpi-execution), all IMPPY ranks
call `transfer` together. Only rank zero calls `consume` on the serial
core layout. Keep IMPPY collective calls such as `solver.observation()`
outside the callback to avoid a deadlock. If you own the loop, call
`advance`, `record`, `finish` and any `write` on all ranks in the same order.

## Replay a saved history

With the command-line driver, add `--bushing-loads` to an assembly run.
It writes `bushing_loads.npz` in the output directory. In either Python
loop, add this call inside `run` after `finish()` or `transfer()` succeeds
to include the recording status and step count.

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
synthetic pulse. Open `results/core-loads/core_loads.bp` in ParaView.

```sh
python -B -P demo/coupling/core_from_loads.py --output results/core-loads
```

To replay your file on this layout, add `--loads bushing_loads.npz` and
choose a fresh output directory. The demo requires intact bushings.
It reads the nominal centre height from `metadata["bushing_centres"]`.
If matching fails, check the units, origin and height of both models.
