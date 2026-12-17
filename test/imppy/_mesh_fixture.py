"""Tiny configured dynamics inputs and manufactured reference meshes."""

import io
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
from mpi4py import MPI

from imppy.config import Config, ConfigInput, build_config
from imppy.geometry.mesh import GmshMesh
from imppy.output import collective_io
from imppy.solver import ExplicitSolver

HEX_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
COMM = MPI.COMM_WORLD
ROOT = Path(__file__).resolve().parents[2]


def tensor_hex_vertices() -> npt.NDArray[np.float64]:
    """Return fresh float64 unit HEX vertices, x fastest (tensor order)."""
    return np.array([(a, b, c) for c in (0.0, 1.0) for b in (0.0, 1.0) for a in (0.0, 1.0)])


def gmsh_hex_vertices() -> npt.NDArray[np.float64]:
    """Fresh float64 unit HEX vertices in Gmsh HEX8 connectivity order."""
    return np.array(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
        dtype=float,
    )


def build_mixed_model(
    gmsh: ModuleType,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Build three linear cells sharing two different interface shapes."""
    gmsh.model.add("imppy_mixed_identity_fixture")
    coordinates = np.array(
        [
            (0, 0, 0),
            (1, 0, 0),
            (1, 1, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (1, 1, 1),
            (0, 1, 1),
            (2, 0, 0),
            (2, 0, 1),
            (1, 0, -1),
        ],
        dtype=np.float64,
    )
    node_tags = np.array([11, 23, 37, 41, 53, 67, 79, 83, 97, 101, 113], dtype=np.int64)
    for entity in (1, 2, 3):
        gmsh.model.addDiscreteEntity(3, entity)
    gmsh.model.mesh.addNodes(3, 1, node_tags, coordinates.ravel())
    # Cell tags deliberately interleave the canonical cell-type blocks.
    gmsh.model.mesh.addElementsByType(1, 5, [7001], node_tags[[0, 1, 2, 3, 4, 5, 6, 7]])
    gmsh.model.mesh.addElementsByType(2, 6, [1009], node_tags[[1, 8, 2, 5, 9, 6]])
    gmsh.model.mesh.addElementsByType(3, 4, [3011], node_tags[[1, 2, 8, 10]])
    gmsh.model.addPhysicalGroup(3, [1, 3], tag=31)
    gmsh.model.setPhysicalName(3, 31, "material_a")
    gmsh.model.addPhysicalGroup(3, [2], tag=47)
    gmsh.model.setPhysicalName(3, 47, "material_b")
    for entity, kind, rows, physical, name in (
        (20, 3, [0, 3, 7, 4], 71, "clamp"),
        (21, 3, [1, 2, 6, 5], 73, "interface"),
        (22, 2, [5, 9, 6], 79, "load"),
    ):
        gmsh.model.addDiscreteEntity(2, entity)
        gmsh.model.mesh.addElementsByType(entity, kind, [9000 + entity], node_tags[rows])
        gmsh.model.addPhysicalGroup(2, [entity], tag=physical)
        gmsh.model.setPhysicalName(2, physical, name)
    return node_tags, coordinates


def configuration(comm: MPI.Intracomm = COMM, **overrides: Mapping[str, object]) -> Any:
    """Resolve authored smoke inputs; optional changes pass validation."""
    # Installed-library checks exercise their authored cases independently
    # of production overrides in the caller's shell. Restore that shell
    # snapshot immediately after input loading; simulation code keeps
    # normal precedence.
    with patch.dict(os.environ):
        for name in tuple(os.environ):
            if name.startswith("IMPY_"):
                del os.environ[name]
        base = ConfigInput.load(
            ROOT / "demo/imppy/gmsh_dolfiny/plate_projectile.json",
            advanced_json=ROOT / "demo/imppy/gmsh_dolfiny/plate_projectile.advanced.json",
        )
    # Only section entries are replaced here; build_config deep-copies the
    # snapshot.
    raw = {section: dict(values) for section, values in base.raw.items()}
    explicit = set(base.explicit)
    sections: dict[str, dict[str, object]] = {
        "parallel": dict(
            use_mpi=comm.size > 1, contact_core_lending="off", constitutive_core_lending="off"
        ),
        "kernels": dict(use_cpp=comm.size > 1, force_integrator="auto", mass_assembly="auto"),
        "model": dict(irs_order=1),
        "scenario": dict(v_bullet=100.0, mu_fric=0.0, rigid_bullet=False, taylor=False),
        "regularization": dict(
            enable_bulk_visc=False, enable_strain_rate_viscosity=False, hourglass_control="off"
        ),
        "distortion": dict(
            dc_mode="off",
            dc_cell=False,
            dc_corner=True,
            corner_force=False,
            delete_collapsed_elements=False,
            enable_geometric_erosion=False,
        ),
        "limits": dict(
            enable_damage=False, enable_bullet_damage=False, enable_element_deletion=False
        ),
        "thermal": dict(enable=False, dilatation=False),
        "time": dict(t_end=3e-8, dt_composite=False, use_plastic_adaptive_dt=False),
        "contact": dict(role="bullet_slave", kn_mode="nodal", kin_contact=False, damping_ratio=0.0),
        "output": dict(
            vtk=False,
            vtk_async=False,
            archive_sources=False,
            contact_diagnostics=False,
            capture=[],
            plastic_cells=False,
            timestep_channels=False,
            event_timers=0,
            threads=1,
        ),
    }
    for section, values in overrides.items():
        sections.setdefault(section, {}).update(values)
    for section, values in sections.items():
        raw[section].update(values)
        explicit.update((section, name) for name in values)
    with redirect_stdout(io.StringIO()):
        return build_config(inputs=ConfigInput(raw, frozenset(explicit)), fem_backend="dolfiny")


def build_pair_model(
    gmsh: ModuleType,
    *,
    interior: bool = True,
    reverse_interior: bool = False,
    layered_plate: bool = False,
    split_master: bool = False,
) -> None:
    """Build a HEX8 pair with optional layers or a shared face edge."""
    if split_master and (layered_plate or not (interior or reverse_interior)):
        raise ValueError("the split requires a single layer with interior queries")
    cube = gmsh_hex_vertices()
    plate, bullet = cube * 1e-3, cube * 1e-3 + [0.0, 0.0, -0.001001]
    if reverse_interior:
        plate[:, :2] = 0.5 * plate[:, :2] + 0.00025
    elif interior:
        bullet[:, :2] = 0.5 * bullet[:, :2] + 0.00025
    plate_layers = 3 if layered_plate else 1
    if layered_plate:
        levels = np.linspace(0.0, 1e-3, plate_layers + 1)
        plate = np.vstack([plate[:4] + np.array([0.0, 0.0, z]) for z in levels])
    gmsh.model.add("imppy_two_body_smoke")
    offset = 0
    plate_cells: list[npt.NDArray[np.int64]] = []
    for entity, name, points in ((1, "plate", plate), (2, "bullet", bullet)):
        gmsh.model.addDiscreteEntity(3, entity)
        split = split_master and entity == (2 if reverse_interior else 1)
        if split:
            # Split the surface at x=0.25 mm under two query nodes.
            seam = points[[0, 3, 7, 4]].copy()
            seam[:, 0] = 0.00025
            points = np.vstack([points, seam])
        nodes = np.arange(1, len(points) + 1) + offset
        offset += len(nodes)
        gmsh.model.mesh.addNodes(3, entity, nodes, points.ravel())
        if split:
            cells = [nodes[:8].copy(), nodes[:8].copy()]
            cells[0][[1, 2, 6, 5]] = nodes[8:]
            cells[1][[0, 3, 7, 4]] = nodes[8:]
        else:
            cells = [nodes[i : i + 8] for i in range(0, len(nodes) - 4, 4)]
        tags = (5001 if entity == 1 else 1009) + np.arange(len(cells))
        if entity == 1:
            plate_cells = cells
        gmsh.model.mesh.addElementsByType(entity, 5, tags, np.concatenate(cells))
        tag = gmsh.model.addPhysicalGroup(3, [entity])
        gmsh.model.setPhysicalName(3, tag, name)
    tag = gmsh.model.addPhysicalGroup(3, [2])
    gmsh.model.setPhysicalName(3, tag, "projectile_instance_0")
    for index, (loop, name) in enumerate(
        zip(HEX_FACES, ("bottom", "top", "back", "right", "front", "left"))
    ):
        entity = gmsh.model.addDiscreteEntity(2, 20 + index)
        boundary = plate_cells
        if layered_plate and index in (0, 1):
            boundary = [plate_cells[0 if index == 0 else -1]]
        if split_master and not reverse_interior and index in (3, 5):
            boundary = [plate_cells[-1 if index == 3 else 0]]
        faces = [cell[list(loop)] for cell in boundary]
        face_tags = [9000 + index + 10 * i for i in range(len(faces))]
        gmsh.model.mesh.addElementsByType(entity, 3, face_tags, np.concatenate(faces))
        tag = gmsh.model.addPhysicalGroup(2, [entity])
        gmsh.model.setPhysicalName(2, tag, name)


def _cleanup_fixture(
    comm: MPI.Intracomm, steps: Iterable[tuple[str, Callable[[], object], bool]]
) -> None:
    """Attempt every agreed teardown phase, keeping the primary failure."""
    primary = sys.exception()
    first = None
    for label, action, root_only in steps:
        try:
            collective_io(comm, label, action, root_only=root_only)
        except Exception as error:
            retained = primary if primary is not None else first
            if retained is None:
                first = error
            else:
                retained.add_note(f"{label}: {type(error).__name__}: {error}")
    if first is not None:
        raise first


@contextmanager
def mesh_fixture(
    comm: MPI.Intracomm = COMM,
    *,
    mixed: bool = False,
    interior: bool = True,
    reverse_interior: bool = False,
    layered_plate: bool = False,
    split_master: bool = False,
    cfg: Config | None = None,
) -> Iterator[GmshMesh]:
    gmsh = mesh = None
    try:

        def create() -> None:
            nonlocal gmsh
            import gmsh as module

            gmsh = module
            gmsh.initialize(interruptible=False)
            gmsh.option.setNumber("General.Terminal", 0)
            if mixed:
                build_mixed_model(gmsh)
                gmsh.model.removePhysicalGroups([(3, 31), (3, 47)])
                gmsh.model.addPhysicalGroup(3, [1, 2, 3], 31)
                gmsh.model.setPhysicalName(3, 31, "plate")
            else:
                build_pair_model(
                    gmsh,
                    interior=interior,
                    reverse_interior=reverse_interior,
                    layered_plate=layered_plate,
                    split_master=split_master,
                )

        collective_io(comm, "smoke mesh construction", create, root_only=True)
        mesh = GmshMesh.from_model(None if gmsh is None else gmsh.model, comm, cfg=cfg)
        yield mesh
    finally:

        def close_mesh() -> None:
            if mesh is not None:
                mesh.close()

        def finalize_gmsh() -> None:
            if gmsh is not None:
                gmsh.finalize()

        _cleanup_fixture(
            comm,
            (
                ("smoke mesh cleanup", close_mesh, False),
                ("smoke Gmsh finalization", finalize_gmsh, True),
            ),
        )


@contextmanager
def output_directory(comm: MPI.Intracomm = COMM) -> Iterator[Path]:
    folder: str | Path | None = collective_io(
        comm, "smoke directory", lambda: tempfile.mkdtemp(prefix="imppy-smoke-"), root_only=True
    )
    folder = Path(comm.bcast(folder, root=0))
    try:
        yield folder
    finally:
        comm.barrier()
        _cleanup_fixture(comm, (("smoke directory cleanup", lambda: shutil.rmtree(folder), True),))


def set_full_damage(solver: ExplicitSolver, body: int) -> None:
    """Set full damage at every material point of one body in the pair."""
    material = solver.material
    selected = material.layout.mat_idx == body
    material.history.damage.vec.NumPy()[selected] = 1.0
    material.history.damage_init.vec.NumPy()[selected] = 1.0


def run(solver: ExplicitSolver, target: float, *, budget: int = 200) -> Any:
    """Bounded tiny solve; never a long impact or convergence study."""
    from imppy.reporting.output import reached_target_time

    while not reached_target_time(solver.time, target):
        if solver.step >= budget:
            raise AssertionError("smoke increment budget exceeded")
        solver.advance(target)
    solver.finish()
    return solver.observation()
