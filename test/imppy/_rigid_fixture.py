"""Unit corner masses on a cube with independent contact nodes."""

from itertools import product
from unittest.mock import create_autospec

import numpy as np
import numpy.typing as npt
from _mesh_fixture import configuration
from mpi4py import MPI

from imppy.constitutive.energy import EnergyTransfers
from imppy.fem.fields import ArrayVector, NodalField
from imppy.fem.mass import NodalMass
from imppy.regncontrol.rigid import RigidConstraintState, RigidRuntime


def rigid_cube(
    points: npt.NDArray[np.float64], *, fixed: bool = False, sweeps: int | None = None
) -> RigidRuntime:
    """Mass 8, centre at the origin, principal inertias 16."""
    cfg = configuration(
        MPI.COMM_SELF,
        scenario=dict(rigid_bullet=True),
        contact=dict(kin_contact=True),
        solvers={} if sweeps is None else dict(pgs_kin_max_sweeps=sweeps),
    )
    nv = 8 + len(points)
    nodes = np.arange(8, dtype=np.int64)
    nodal = np.ones(nv)
    nodal[8:] = 2.0
    masses = np.tile(nodal, 3)
    inverse = 1.0 / masses
    if fixed:
        inverse[2 * nv + 8 :] = 0.0
    mass = create_autospec(
        NodalMass, instance=True, array=masses, inverse=inverse, owned=None, bullet_vertices=nodes
    )
    displacement = create_autospec(NodalField, instance=True, vec=ArrayVector(np.zeros(3 * nv)))
    runtime = RigidRuntime.build(
        cfg,
        nodal_mass=mass,
        displacement=displacement,
        indices=nodes,
        reference=np.array(list(product((-1.0, 1.0), repeat=3))),
        plate_indices=np.arange(8, nv, dtype=np.int64),
        plate_reference=points,
        n_vertices=nv,
        contact_length=0.1,
        handover_depth=0.01,
        energy_transfers=EnergyTransfers(),
        state=RigidConstraintState(),
        pgs_fail=[None],
        pgs_forensic=[None],
    )
    assert runtime is not None
    return runtime
