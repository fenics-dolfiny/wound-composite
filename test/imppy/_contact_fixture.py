"""Shared fixtures for motion prescribed at a contact interface."""

import io
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
from _mesh_fixture import configuration

from imppy.config import Config
from imppy.geometry.mesh import GmshMesh
from imppy.solver import ExplicitSolver

DT = 2e-9
UM = 1e-6


def contact_extension() -> ModuleType:
    """Verify the contact module before direct single-thread calls."""
    from imppy.contact.kernels import cpp_kernels

    cpp_kernels(1)
    return import_module("imppy.contact.cpp._contact_cpp")


def contact_from_config(
    cfg: Config, mesh: GmshMesh, directory: Path | None = None
) -> ExplicitSolver:
    return ExplicitSolver(
        cfg,
        mesh,
        fixed_boundary=None,
        maximum_dt=DT,
        monitor=io.StringIO(),
        output_directory=directory,
    )


def contact_solver(
    mesh: GmshMesh,
    role: str,
    native: bool,
    *,
    opposite: bool = False,
    orphan_node_policy: str = "retain",
    output_directory: Path | None = None,
    **options: object,
) -> ExplicitSolver:
    cfg = configuration(
        kernels=dict(use_cpp=native),
        contact=dict(role=role, friction_penalty_factor=0.5, grace_transits=1.0, **options),
        limits=dict(
            enable_damage=True, enable_element_deletion=True, orphan_node_policy=orphan_node_policy
        ),
        scenario=dict(mu_fric=0.5),
        debug=dict(opposite_overlap=opposite),
        output=dict(contact_diagnostics=output_directory is not None),
    )
    instance = contact_from_config(cfg, mesh, output_directory)
    _, _, kernels = instance.contact.runtime.active_inputs()
    assert bool(kernels.source_sha256) == native
    return instance


def sample(solver: ExplicitSolver, step: int, x: float | None, z: float) -> dict[str, Any]:
    """Set motion in metres. Keep in-plane displacements if x is None."""
    moving = solver.mesh.coordinates[:, 2] < 0
    u = solver.displacement.values
    if x is None:
        position = u[:, moving]  # Boolean indexing copies the old positions.
        position[2] = z
    else:
        position = np.array([x, 0.0, z])[:, None]
    solver.velocity.values[:, moving] = (position - u[:, moving]) / DT
    u[:, moving] = position
    diag = solver.contact.runtime.evaluate(DT, do_viz=False, step=step, time=step * DT)
    assert diag["fwd_rejected_engaged"] == diag["rev_rejected_engaged"] == 0
    return diag


def load_with_slip(solver: ExplicitSolver) -> dict[str, Any]:
    """Close the gap, then load both normal and tangential springs."""
    sample(solver, 0, 0.0, 0.0)
    sample(solver, 1, 0.0, 1.25 * UM)
    return sample(solver, 2, 0.025 * UM, 1.5 * UM)


def check_force(solver: ExplicitSolver, tangential: float, normal: float) -> None:
    forces = solver.contact.force.reshape(3, -1)
    moving = solver.mesh.coordinates[:, 2] < 0
    np.testing.assert_allclose(forces.sum(axis=1), 0.0, rtol=0.0, atol=2e-13)
    np.testing.assert_allclose(
        forces[:, moving].sum(axis=1), [-tangential, 0.0, -normal], rtol=2e-11, atol=2e-13
    )


def contact_parameters(**options: object) -> dict[str, object]:
    """Set up an undamped, frictionless step on a unit mesh."""
    values: dict[str, object] = dict(
        kn=1,
        cn=0,
        kt=0,
        cap=np.inf,
        mu=0,
        tau=0,
        dt=1,
        time=1,
        step=1,
        penalty_multiplier=1,
        grace=0,
        h=1,
        pen_warn=1,
        cbrt_eps=np.cbrt(np.finfo(float).eps),
        use_tau=False,
        spring_only=True,
        speculative=False,
        geometry=False,
        fric_debug=False,
        viz=False,
        dump=False,
        threads=1,
        reduction_block=32,
    )
    return values | options
