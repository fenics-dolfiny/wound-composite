"""Numerical inertia and physical removed-mass policies.

NodalMass owns mesh-dependent assembly. These array operations implement
inverse mass, orphan treatment and removed momentum/energy accounting.
"""

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from imppy.mpi import distributed as ds
from imppy.reporting import diagnostics as diag

if TYPE_CHECKING:
    from types import SimpleNamespace
    from typing import TypedDict

    from mpi4py.MPI import Intracomm

    from imppy.config import Config
    from imppy.fem.fields import ArrayField

    class _MassSnapshot(TypedDict):
        mlump: npt.NDArray[np.float64]
        minv: npt.NDArray[np.float64]
        physical_mass: npt.NDArray[np.float64]
        removed_mass: npt.NDArray[np.float64]
        inertia_activity: npt.NDArray[np.float64] | None


class MassPolicy:
    __slots__ = ()

    if TYPE_CHECKING:
        cfg: Config
        array: npt.NDArray[np.float64]
        physical: npt.NDArray[np.float64]
        removed: npt.NDArray[np.float64]
        inverse: npt.NDArray[np.float64]
        inertia_cell: ArrayField
        owned: npt.NDArray[np.bool_] | None
        bullet_vertices: npt.NDArray[np.int64]
        comm: Intracomm | None

        @property
        def space(self) -> "SimpleNamespace": ...

    def snapshot(self) -> "_MassSnapshot":
        """Copy numerical/physical inertia for a coupled removal rollback.

        Include optional cell activity: relumping advances it before
        assembly, so a failed removal must restore it with the mass arrays.
        """
        return dict(
            mlump=self.array.copy(),
            minv=self.inverse.copy(),
            physical_mass=self.physical.copy(),
            removed_mass=self.removed.copy(),
            inertia_activity=(
                None
                if getattr(self, "inertia_cell", None) is None
                else self.inertia_cell.vec.FV().NumPy().copy()
            ),
        )

    def restore(self, snapshot: "_MassSnapshot") -> None:
        """Restore inertia in place; retained arrays stay valid."""
        self.array[:] = snapshot["mlump"]
        self.inverse[:] = snapshot["minv"]
        self.physical[:] = snapshot["physical_mass"]
        self.removed[:] = snapshot["removed_mass"]
        if snapshot["inertia_activity"] is not None:
            self.inertia_cell.vec.FV().NumPy()[:] = snapshot["inertia_activity"]

    @staticmethod
    def inverse_values(mass: npt.ArrayLike, free: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Private inverse of the actual mass; zero/blocked DOFs stay zero.

        A frozen orphan has exactly zero inertia. Positive live inertia has
        its actual reciprocal, never a dimensional denominator offset.
        """
        if np.iscomplexobj(mass):
            raise ValueError("real nodal mass required")
        mass, free = np.asarray(mass, dtype=float), np.asarray(free)
        if (
            mass.ndim != 1
            or free.shape != mass.shape
            or free.dtype.kind != "b"
            or not np.all(np.isfinite(mass))
            or np.any(mass < 0.0)
        ):
            raise ValueError(
                "finite nonnegative nodal mass and matching boolean free mask required"
            )
        inverse = np.zeros_like(mass)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            np.divide(1.0, mass, out=inverse, where=free & (mass > 0.0))
        if not np.all(np.isfinite(inverse)):
            raise FloatingPointError("positive nodal mass has unrepresentable reciprocal")
        return inverse

    def record_removed_mass_momentum(
        self,
        old_mass: npt.NDArray[np.float64],
        old_physical: npt.NDArray[np.float64],
        velocity: npt.NDArray[np.float64],
        *,
        numerical_velocity: npt.NDArray[np.float64] | None = None,
    ) -> None:
        """Record removed mass/momentum; numerical removal may be centered.

        KE is booked by the removal transaction. The physical momentum
        audit retains its existing incoming-half-velocity sampling in every
        mode.
        """
        nv = self.space.mesh.nv
        owned = np.ones_like(self.array, dtype=bool) if self.owned is None else self.owned
        dm = old_mass - self.array
        self.removed[0] += np.sum(dm[:nv][owned[:nv]])
        # Form this after the first update, preserving partial state if it
        # fails.
        physical_loss = old_physical - self.physical
        self.removed[1] += np.sum(physical_loss[:nv][owned[:nv]])
        # Account: two mass losses, whole-body momenta at 2:8, projectile
        # momenta at 8:14 (numerical then physical), projectile physical
        # mass at 14.
        for start, delta in ((2, dm), (5, physical_loss)):
            sample = (
                numerical_velocity if start == 2 and numerical_velocity is not None else velocity
            )
            momentum = np.where(owned, delta * sample, 0.0).reshape(3, nv)
            self.removed[start : start + 3] += momentum.sum(axis=1)
            self.removed[start + 6 : start + 9] += momentum[:, self.bullet_vertices].sum(axis=1)
        # The projectile's own share of physical loss is the physical mass
        # removed from its vertices. Target and bullet are meshed apart
        # (contact, no shared vertex), so this is the bullet material that
        # was removed and removed[1] minus it is the plate's.
        self.removed[14] += np.sum(
            np.where(owned[:nv], physical_loss[:nv], 0.0)[self.bullet_vertices]
        )

    def audit(self, velocity: npt.NDArray[np.float64]) -> dict[str, float | list[float] | str]:
        """Audit physical/numerical mass/momentum in one owner-only SUM.

        floor_mass is the output key for numerical minus surviving physical
        mass; it does not denote an added minimum nodal-mass threshold.
        """
        nv = self.space.mesh.nv
        owned = np.ones_like(self.array, dtype=bool) if self.owned is None else self.owned
        om = diag.orphan_mass(self.array, self.physical, owned)  # the monitor rows' own mask
        numerical_p = np.where(owned, self.array * velocity, 0.0).reshape(3, nv)
        physical_p = np.where(owned, self.physical * velocity, 0.0).reshape(3, nv)
        owned_orphan = (self.physical == 0.0) & owned
        # SUM packet: five scalars, orphan momentum (3), removal account
        # (15), surviving numerical/physical and projectile momenta (4x3),
        # projectile orphan count.
        values = np.r_[
            np.sum(self.physical[:nv][owned[:nv]]),
            np.sum(self.array[:nv][owned[:nv]]),
            np.sum(om[:nv]),
            np.sum(owned_orphan[:nv]),
            diag.orphan_kinetic(om, velocity),
            np.sum((om * velocity).reshape(3, nv), axis=1),
            self.removed,
            numerical_p.sum(axis=1),
            physical_p.sum(axis=1),
            numerical_p[:, self.bullet_vertices].sum(axis=1),
            physical_p[:, self.bullet_vertices].sum(axis=1),
            # the bullet's orphan nodes, one more lane of the same
            # owner-only SUM; the plate's are the rest (the bodies are
            # meshed apart, no shared vertex)
            np.sum(owned_orphan[:nv][self.bullet_vertices]),
        ]
        values = ds.reduce_sum(self.comm, values)
        removed = values[
            8:23
        ]  # Same 15-entry layout as record_removed_mass_momentum, now globally summed.
        momenta = values[23:35].reshape(4, 3)
        return dict(
            orphan_node_policy=self.cfg.limits.orphan_node_policy,
            surviving_mass=float(values[0]),
            numerical_mass=float(values[1]),
            floor_mass=float(values[1] - values[0]),
            orphan_mass=float(values[2]),
            orphan_nodes=int(values[3]),
            orphan_kinetic=float(values[4]),
            orphan_momentum=values[5:8].tolist(),
            removed_mass=float(removed[0]),
            removed_physical_mass=float(removed[1]),
            removed_momentum=removed[2:5].tolist(),
            removed_physical_momentum=removed[5:8].tolist(),
            removed_bullet_momentum=removed[8:11].tolist(),
            removed_bullet_physical_momentum=removed[11:14].tolist(),
            removed_bullet_physical_mass=float(removed[14]),
            numerical_momentum=momenta[0].tolist(),
            physical_momentum=momenta[1].tolist(),
            bullet_numerical_momentum=momenta[2].tolist(),
            bullet_physical_momentum=momenta[3].tolist(),
            orphan_nodes_bullet=int(values[35]),
            orphan_nodes_plate=int(values[3] - values[35]),
        )
