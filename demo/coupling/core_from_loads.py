"""Map bushing histories to P1 force and moment fields on a core mesh.

Run without arguments for a synthetic axial pulse on four bushings.
Use --loads to read bushing_loads.npz for the same layout and frame.
The four central vertices are at a 70 mm pitch. The source frame is
centred in plan, with each nominal bushing centre at mid-height.
The core layout uses z = 0 for these centres. The demo writes DOLFINx
fields for inspection or a later solve. It does not solve the core.
"""

import argparse
import tempfile
from pathlib import Path

import dolfinx
import numpy as np
from mpi4py import MPI

from imppy.loads import BushingLoads, assign_vertex_values
from wound_composite.core.layout.templates import sandwich


def synthetic_loads(path: Path) -> Path:
    """Write a half-sine pulse on four bushings at (+/-35, +/-35) mm."""
    centres = np.array([[0.035, 0.035], [0.035, -0.035], [-0.035, -0.035], [-0.035, 0.035]])
    centres = np.c_[centres, np.full(4, 0.0205)]
    step = 0.5e-6
    time = np.arange(80, dtype=np.float64) * step
    upper = time + 0.5 * step
    lower = np.r_[0.0, upper[:-1]]
    n = len(time)
    pulse = np.sin(np.pi * np.clip(time / 30e-6, 0.0, 1.0)) * 2e4  # [N]
    impulse = np.zeros((n, 4, 3))
    impulse[:, :, 2] = (pulse * (upper - lower))[:, None]
    # Free translation of each mass. Centres are sampled before the
    # kick, velocities and kinetic energies immediately afterwards.
    mass = 0.0143
    velocity = impulse.cumsum(axis=0) / mass
    centre = np.broadcast_to(centres, (n, 4, 3)).copy()
    centre[1:] += step * velocity[:-1].cumsum(axis=0)
    inertia = np.broadcast_to(np.diag([2.5e-6, 2.5e-6, 8.8e-7]), (4, 3, 3))
    BushingLoads(
        names=tuple(f"bushing_{i}" for i in range(4)),
        reference_centre=centres,
        reference_mass=np.full(4, mass),
        reference_inertia=inertia.copy(),
        axis=np.tile([0.0, 0.0, 1.0], (4, 1)),
        time=time,
        lower=lower,
        upper=upper,
        impulse=impulse,
        angular_impulse=np.zeros_like(impulse),
        centre=centre,
        velocity=velocity,
        mass=np.full((n, 4), mass),
        inertia=np.broadcast_to(inertia, (n, 4, 3, 3)).copy(),
        angular_velocity=np.zeros((n, 4, 3)),
        rotation=np.broadcast_to(np.eye(3), (n, 4, 3, 3)).copy(),
        kinetic_energy=0.5 * mass * np.sum(velocity**2, axis=2),
        nonrigid_kinetic_energy=np.zeros((n, 4)),
        nonrigid_displacement=np.zeros((n, 4)),
        removed_mass=np.zeros((n, 4)),
        metadata={
            "source": "synthetic half-sine pulse",
            "frame": "assembly",
            "status": "completed",
            "bushing_centres": centres.tolist(),
        },
    ).save(path)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--loads", type=Path, help="assembly bushing_loads.npz")
    parser.add_argument("--steps", type=int, default=40, help="core time steps")
    parser.add_argument("--output", type=Path, help="directory for the load fields")
    args = parser.parse_args(argv)
    if MPI.COMM_WORLD.size > 1:
        raise RuntimeError("the core model runs serially")
    if args.steps < 1:
        parser.error("--steps must be positive")
    output = args.output or Path(tempfile.mkdtemp(prefix="core-from-loads-"))
    output.mkdir(parents=True, exist_ok=True)
    if (output / "core_loads.bp").exists() or (
        not args.loads and (output / "synthetic.npz").exists()
    ):
        parser.error("choose a new output directory")
    path = args.loads or synthetic_loads(output / "synthetic.npz")
    loads = BushingLoads.read(path)
    if not len(loads.time):
        parser.error("the archive contains no accepted increments")
    if loads.metadata.get("status", "completed") != "completed":
        parser.error("the demo needs a completed history")
    if np.any(loads.removed_mass > 0) or np.any(loads.mass == 0):
        parser.error("this rigid-bushing example requires intact bushings")
    end = loads.upper[-1]
    print(f"{len(loads.names)} bushings, {len(loads.time)} increments, to {end:.4g} s")

    # The outer ring of this layout carries no applied load.
    layout = sandwich(
        n=np.array([4, 4]),
        spacing=np.array([0.07, 0.07]),
        height=0.033,
        radius=0.004,
        connectivity_radius=0.071,
    )
    if "bushing_centres" not in loads.metadata:
        parser.error("this layout needs nominal bushing centres in the metadata")
    nominal_height = loads.metadata["bushing_centres"][0][2]
    shift = np.array([0.105, 0.105, -nominal_height])
    index = loads.match(layout.x, translation=shift)
    points = layout.x[index] - shift
    mass, inertia = loads.reference_mass, loads.reference_inertia  # per bushing
    for name, m, tensor in zip(loads.names, mass, inertia, strict=True):
        principal = np.linalg.eigvalsh(tensor)
        print(f"  {name}: mass {m * 1e3:.2f} g, principal inertia {principal} kg m^2")

    # Core time grid; the resampling preserves every bushing's impulse.
    grid = np.linspace(loads.lower[0], end, args.steps + 1)
    force, moment = loads.resample(grid, points=points)
    width = np.diff(grid)[:, None, None]
    np.testing.assert_allclose(
        (force * width).sum(axis=0), loads.total_impulse(), rtol=1e-10, atol=1e-15
    )

    angular = loads.angular_impulse + np.cross(loads.centre - points, loads.impulse)
    np.testing.assert_allclose(
        (moment * width).sum(axis=0), angular.sum(axis=0), rtol=1e-10, atol=1e-15
    )
    space = dolfinx.fem.functionspace(layout.mesh, ("P", 1, (3,)))
    f_ext = dolfinx.fem.Function(space, name="bushing_force")
    m_ext = dolfinx.fem.Function(space, name="bushing_moment")
    with dolfinx.io.VTXWriter(MPI.COMM_SELF, output / "core_loads.bp", [f_ext, m_ext]) as writer:
        for k in range(args.steps):
            assign_vertex_values(f_ext, layout.x[index], force[k])
            assign_vertex_values(m_ext, layout.x[index], moment[k])
            writer.write(0.5 * (grid[k] + grid[k + 1]))
    peak = int(np.argmax(np.linalg.norm(force.sum(axis=1), axis=1)))
    print(f"core step {peak}: [{grid[peak]:.4g}, {grid[peak + 1]:.4g}] s has the peak load")
    for name, row, value in zip(loads.names, index, force[peak], strict=True):
        x, y = layout.x[row, :2]
        print(f"  {name} -> core bushing at ({x:.3f}, {y:.3f}) m: F = {value.round(1)} N")
    print(f"load fields: {output / 'core_loads.bp'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
