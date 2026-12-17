"""Pass accepted increments directly to a structural core model.

Call transfer(solver, layout, translation, consume) with an existing
assembly solver. The origin shift maps source coordinates into core
coordinates, in metres. The callback on rank zero receives the load
interval and two vector P1 functions. Read or copy the functions there.
Their storage is reused on the next step. This is one-way coupling.
"""

from collections.abc import Callable

import dolfinx
import numpy as np
from numpy import typing as npt

from imppy.coupling import BushingLoads, LoadIncrement
from imppy.loads import assign_vertex_values, match_centres
from imppy.mpi.distributed import collective_phase
from imppy.reporting.output import reached_target_time
from imppy.solver import ExplicitSolver
from wound_composite.core.layout import Layout


def transfer(
    solver: ExplicitSolver,
    layout: Layout,
    translation: npt.ArrayLike,
    consume: Callable[[LoadIncrement, dolfinx.fem.Function, dolfinx.fem.Function], None],
) -> BushingLoads:
    """Advance the assembly and deliver each load to its core vertex."""
    loads = BushingLoads(solver)
    root = solver.comm is None or solver.comm.rank == 0
    # A Layout owns a serial mesh, even in a distributed source run.
    with collective_phase(solver.comm, "prepare core loads"):
        if root:
            shift = np.asarray(translation, dtype=np.float64)
            if shift.shape != (3,):
                raise ValueError("the moment transfer needs a 3D translation")
            index = match_centres(loads.reference_centre, layout.x, translation=shift)
            vertices = layout.x[index]
            space = dolfinx.fem.functionspace(layout.mesh, ("P", 1, (3,)))
            force = dolfinx.fem.Function(space, name="bushing_force")
            moment = dolfinx.fem.Function(space, name="bushing_moment")

    end = solver.cfg.time.t_end
    while not reached_target_time(solver.time, end):
        solver.advance(end)
        increment = loads.record()
        with collective_phase(solver.comm, "apply core loads"):
            if root:
                assign_vertex_values(force, vertices, increment.force)
                assign_vertex_values(moment, vertices, increment.moment_about(vertices - shift))
                consume(increment, force, moment)
    solver.finish()
    return loads
