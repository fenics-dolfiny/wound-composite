"""Distortion-control forces and impulses on physical nodal geometry.

Reference corner gradients use Basix's vertex order. This owner coordinates
barrier fields, corner forces and velocity corrections with body selection,
work accounts and checkpoint state. The selected regncontrol kernels supply
the force and projection laws.
"""

from __future__ import annotations

import copy
import sys
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, TextIO

import numpy as np
import numpy.typing as npt

from imppy.fem.fields import ArrayField, as_array
from imppy.fem.operators import _basis, _mapped, _readonly, assemble_piola
from imppy.mpi import distributed as ds
from imppy.regncontrol.body_policy import dc_body_mask, dc_selection
from imppy.regncontrol.distortion_control import (
    CornerForcePairCache,
    CornerForceState,
    DistortionControlState,
    DistortionReferenceTables,
    apply_dc_impulse,
    arm_corner_force_pairs,
    build_corner_force_pairs,
    evaluate_corner_force,
    update_dc_fields,
)
from imppy.regncontrol.kernels import select_regncontrol_kernels
from imppy.regncontrol.runtime import DeformationMetrics

if TYPE_CHECKING:
    from types import SimpleNamespace
    from typing import TypedDict

    from imppy.config import Config
    from imppy.constitutive.runtime import ConstitutiveRuntime
    from imppy.fem.admissibility import CellAdmissibility
    from imppy.fem.cells import CellActivity
    from imppy.fem.mass import NodalMass
    from imppy.fem.material import MaterialStateAdapter
    from imppy.fem.operators import Geometry
    from imppy.regncontrol.distortion_control import CornerForcePairs
    from imppy.regncontrol.distributed import DistributedRegnControl
    from imppy.regncontrol.kernels import RegnControlKernels
    from imppy.reporting.runtime import MomentumAccount

    _F64 = npt.NDArray[np.float64]

    class _DistortionSnapshot(TypedDict):
        dc: DistortionControlState
        fields: tuple[_F64, ...]
        corner_force: tuple[_F64, _F64, dict[str, float]] | None


def prepare_distortion_geometry(
    cfg: Config, geometry: Geometry, cell_bodies: npt.ArrayLike
) -> Geometry:
    """Build reference tables required by the enabled numerical controls.

    Return geometry directly when no corner or composite-step table is
    needed. Build before material kinematics so its cache uses the final
    geometry identity. This routine creates no live force or material
    history.
    """
    corner = cfg.distortion.enable_dc_impulse or cfg.distortion.corner_force
    if not (corner or cfg.time.dt_composite):
        return geometry
    bodies = np.asarray(cell_bodies)
    if bodies.shape != (geometry.n_cells,) or np.any((bodies != 0) & (bodies != 1)):
        raise ValueError("distortion cell labels must match the material layout")
    hel = gradients = None
    if corner:
        import basix

        hel = np.empty(geometry.n_cells)
        gradients = np.zeros((geometry.n_cells, 8, 8, 3))

        kind_by_size = {4: "tetrahedron", 6: "prism", 8: "hexahedron"}
        for width in sorted(kind_by_size):
            take = np.flatnonzero(geometry.nvert == width)
            if not len(take):
                continue
            nodes = geometry.elverts[take, :width]
            coordinates = geometry.reference_coordinates[nodes]
            distance = np.linalg.norm(
                coordinates[:, :, None, :] - coordinates[:, None, :, :], axis=-1
            )
            distance[:, np.arange(width), np.arange(width)] = np.inf
            hel[take] = distance.min(axis=(1, 2))
            if np.any(~np.isfinite(hel[take])) or np.any(hel[take] <= 0.0):
                raise ValueError("reference corner length must be finite and positive")
            kind = kind_by_size[width]
            corners = np.asarray(basix.geometry(getattr(basix.CellType, kind)))
            shape, derivative = _basis(kind, corners)
            _, grad, _ = _mapped(geometry.reference_coordinates, nodes, shape, derivative)
            gradients[take, :width, :width] = grad
    table = DistortionReferenceTables(
        geometry.gradN,
        None if gradients is None else _readonly(gradients),
        geometry.elverts,
        geometry.nvert,
        geometry.nvert if corner else None,
        geometry.gp2el,
        _readonly(bodies, np.int32) if corner else None,
        8,
        dc_selection(cfg, bodies, geometry.gp2el) if corner else None,
    )
    return replace(geometry, dc_tables=table, hel=None if hel is None else _readonly(hel))


def _corner_pairs(cfg: Config, geometry: Geometry, mass: NodalMass) -> CornerForcePairs:
    """Build armed corner-plane pairs and their mass/stiffness data."""
    import basix

    table = geometry.dc_tables
    if (
        table is None
        or table.cell_body_labels is None
        or table.corner_counts is None
        or geometry.hel is None
    ):
        raise ValueError("corner forces require reference body labels, corner counts and lengths")
    parent, corners, neighbors = [], [], []
    kinds = {4: "tetrahedron", 6: "prism", 8: "hexahedron"}
    for width in sorted(kinds):
        take = np.flatnonzero(
            (geometry.nvert == width)
            & ((table.cell_body_labels == 0) if cfg.scenario.rigid_bullet else True)
        )
        if not len(take):
            continue
        points = np.asarray(basix.geometry(getattr(basix.CellType, kinds[width])))
        adjacency = []
        for index, point in enumerate(points):
            if width == 8:
                others = [
                    np.flatnonzero(
                        np.all(points == np.where(np.arange(3) == axis, 1.0 - point, point), axis=1)
                    )[0]
                    for axis in range(3)
                ]
            elif width == 6:
                others = [i for i, q in enumerate(points) if i != index and q[2] == point[2]]
                others += [
                    int(
                        np.flatnonzero(
                            np.all(points == [point[0], point[1], 1.0 - point[2]], axis=1)
                        )[0]
                    )
                ]
            else:
                others = [i for i in range(width) if i != index]
            if len(others) != 3:
                raise ValueError(
                    "reference corner does not have the original three adjacent neighbors"
                )
            adjacency.append(others)
        nodes = geometry.elverts[take, :width]
        parent.append(np.repeat(take, width))
        corners.append(nodes.ravel())
        neighbors.append(nodes[:, np.asarray(adjacency)].reshape(-1, 3))
    pel = np.concatenate(parent) if parent else np.empty(0, dtype=np.int64)
    va = np.concatenate(corners) if corners else np.empty(0, dtype=np.int64)
    nb = np.concatenate(neighbors) if neighbors else np.empty((0, 3), dtype=np.int64)
    vb, vd, ve = nb.T
    length = geometry.hel[pel]
    ref = geometry.reference_coordinates
    pel, va, vb, vd, ve, length, orientation = arm_corner_force_pairs(
        cfg=cfg,
        pel=pel,
        va=va,
        vb=vb,
        vd=vd,
        ve=ve,
        L0=length,
        Xa=ref[va],
        Xb=ref[vb],
        Xd=ref[vd],
        Xe=ref[ve],
        elmat=table.cell_body_labels,
        n_elsel=int(
            np.count_nonzero(
                (table.cell_body_labels == 0)
                if cfg.scenario.rigid_bullet
                else np.ones(geometry.n_cells, bool)
            )
        ),
    )
    return build_corner_force_pairs(
        cfg=cfg,
        pel=pel,
        va=va,
        vb=vb,
        vd=vd,
        ve=ve,
        L0=length,
        sref=orientation,
        elmat=table.cell_body_labels,
        hel=geometry.hel,
        elverts=geometry.elverts,
        ncor=table.corner_counts,
        n_el=geometry.n_cells,
        c_plate=cfg.properties.plate.c_wave,
        c_bullet=cfg.properties.bullet.c_wave,
        mlump_arr=mass.array,
    )


class DistortionControl:
    """Own the distortion-control geometry, fields and rollback state.

    Force fields, corner pairs and velocity projection share the material's
    geometry, point layout, mass and communicator. Disabled channels retain
    no live force state. DistortionRuntime below adapts these shared owners
    to the numerical kernels and their collective publication phases. The
    outer transaction retains its mandatory whole-cell validity check.
    """

    def __init__(
        self,
        cfg: Config,
        material: MaterialStateAdapter,
        mass: NodalMass,
        *,
        mechanics: DistributedRegnControl | None = None,
        cell_guard: CellAdmissibility | None = None,
        kernels: RegnControlKernels | None = None,
    ) -> None:
        self.material, self.geometry, self.mass = material, material.geometry, mass
        self.kernels = (
            select_regncontrol_kernels(cfg, comm=material.runtime.comm)
            if kernels is None
            else kernels
        )
        if (
            cfg.distortion.enable_dc_impulse or cfg.distortion.corner_force or cfg.time.dt_composite
        ) and self.geometry.dc_tables is None:
            raise ValueError("prepare distortion geometry before constructing material records")
        self.dc = DistortionControlState.build(pgs_fail=[None], pgs_forensic=[None])
        self.fields = (
            tuple(
                ArrayField(np.zeros(self.geometry.n_gp), f"Pdc{i}{j}")
                for i in range(3)
                for j in range(3)
            )
            if cfg.distortion.enable_dc
            else ()
        )
        self.kappa = (
            material.layout.kappa + (4.0 / 3.0) * material.layout.mu
            if cfg.distortion.enable_dc
            else None
        )
        self.control_mask = (
            dc_body_mask(cfg, material.layout.mat_idx[material.layout.offsets[:-1]])
            if cfg.distortion.enable_dc
            else None
        )
        if self.control_mask is not None:
            self.control_mask.setflags(write=False)
        self.corner_force = (
            CornerForceState.build(material.runtime.displacement.vec, self.geometry.n_vertices)
            if cfg.distortion.corner_force
            else None
        )
        self.pairs = (
            _corner_pairs(cfg, self.geometry, mass) if cfg.distortion.corner_force else None
        )
        self.runtime = DistortionRuntime(
            material.runtime,
            mass,
            self.dc,
            self.corner_force,
            self.pairs,
            self.geometry.reference_coordinates,
            material.points,
            mechanics,
            self.kernels,
            cell_guard if cfg.distortion.dc_cell and cfg.distortion.enable_dc_impulse else None,
        )

    @classmethod
    def build(
        cls,
        cfg: Config,
        material: MaterialStateAdapter,
        mass: NodalMass,
        *,
        mechanics: DistributedRegnControl | None = None,
        cell_guard: CellAdmissibility | None = None,
        kernels: RegnControlKernels | None = None,
    ) -> DistortionControl:
        if cfg is not material.runtime.cfg:
            raise ValueError("distortion and material owners must share one resolved configuration")
        return cls(cfg, material, mass, mechanics=mechanics, cell_guard=cell_guard, kernels=kernels)

    def refresh_barrier(self) -> None:
        cfg = self.material.runtime.cfg
        if self.fields:
            update_dc_fields(
                cfg=cfg,
                state=self.dc,
                cells=self.material.cells,
                dc_kappa_gp=self.kappa,
                pdc_gf=self.fields,
                dhat=cfg.distortion.dc_r_act - cfg.distortion.dc_r,
                mgp_diag=self.material.runtime.weights.reference_weights,
                gp_counts=self.material.layout.counts,
                svd=self.material.points.svd,
                parallel=self.runtime.mechanics,
                kernels=self.kernels,
                cell_mask=self.control_mask,
            )

    def barrier_force(self) -> npt.NDArray[np.float64]:
        # active_count is globally agreed by update_dc_fields. had_force is
        # deliberately local (it controls clearing local GP fields) and
        # cannot choose a collective publication/work branch on MPI.
        if not self.fields or self.dc.active_count[0] <= 0:
            self.dc.force_live[0] = False
            return np.zeros(3 * self.geometry.n_vertices)
        piola = np.stack([as_array(field.vec) for field in self.fields], axis=1).reshape(-1, 3, 3)
        self.dc.force_live[0] = True
        return assemble_piola(self.geometry, piola, activity=self.material.cells.array)

    def evaluate_corner_force(
        self, dt: float, *, step: int, time: float, monitor: TextIO | None = None
    ) -> npt.NDArray[np.float64]:
        if self.corner_force is not None:
            self.runtime.evaluate(
                dt, step=step, time=time, monitor=sys.stderr if monitor is None else monitor
            )
            return self.corner_force.array
        return np.zeros(3 * self.geometry.n_vertices)

    def corner_force_rows(self) -> npt.NDArray[np.float64]:
        return (
            self.runtime.stiffness()
            if self.corner_force is not None
            else np.zeros(self.geometry.n_vertices)
        )

    def removal_endpoint(
        self, activity_before: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], float]:
        return self.runtime.removal_endpoint(activity_before)

    def apply_impulse(
        self,
        velocity: npt.NDArray[np.float64],
        dt: float,
        internal_force: npt.NDArray[np.float64],
        rhs: npt.NDArray[np.float64],
        *,
        step: int,
        time: float,
        monitor: TextIO | None = None,
        momentum: MomentumAccount | None = None,
    ) -> None:
        if self.material.runtime.cfg.distortion.enable_dc_impulse:
            self.runtime.apply_impulse(
                velocity,
                dt,
                internal_force,
                rhs,
                step=step,
                time=time,
                monitor=sys.stderr if monitor is None else monitor,
                momentum=momentum,
            )

    def snapshot(self) -> _DistortionSnapshot:
        return dict(
            dc=copy.deepcopy(self.dc),
            fields=tuple(as_array(field.vec).copy() for field in self.fields),
            corner_force=None
            if self.corner_force is None
            else (
                self.corner_force.array.copy(),
                self.corner_force.knode.copy(),
                copy.deepcopy(self.corner_force.stats),
            ),
        )

    def restore(self, saved: _DistortionSnapshot) -> None:
        corner = saved["corner_force"]
        if len(saved["fields"]) != len(self.fields) or (corner is None) != (
            self.corner_force is None
        ):
            raise ValueError("distortion snapshot does not match the enabled controls")
        for description in fields(self.dc):
            target, value = (
                getattr(self.dc, description.name),
                getattr(saved["dc"], description.name),
            )
            if isinstance(target, dict):
                target.clear()
                target.update(copy.deepcopy(value))
            elif target is not None:
                target[:] = copy.deepcopy(value)
        for owner, value in zip(self.fields, saved["fields"]):
            as_array(owner.vec)[:] = value
        if self.corner_force is not None and corner is not None:
            force, rows, stats = corner
            self.corner_force.array[:] = force
            self.corner_force.knode[:] = rows
            self.corner_force.stats.clear()
            self.corner_force.stats.update(copy.deepcopy(stats))
            object.__setattr__(self.corner_force, "cache", CornerForcePairCache())


@dataclass(frozen=True, slots=True)
class DistortionRuntime:
    """DC/CORNER_FORCE live-owner adapters; the driver owns time levels."""

    material: ConstitutiveRuntime
    mass: NodalMass
    dc: DistortionControlState
    corner_force: CornerForceState | None
    pairs: CornerForcePairs | None
    reference: npt.NDArray[np.float64]
    points: DeformationMetrics
    mechanics: DistributedRegnControl | None
    kernels: RegnControlKernels
    cell_guard: CellAdmissibility | None = None

    def evaluate(self, dt: float, *, step: int, time: float, monitor: TextIO) -> None:
        mat = self.material
        if self.corner_force is None or self.pairs is None:
            raise RuntimeError("corner force evaluation requires prepared pairs and force storage")
        evaluate_corner_force(
            dt,
            cfg=mat.cfg,
            pairs=self.pairs,
            ref_coords=self.reference,
            n_verts=mat.n_vertices,
            knode=self.corner_force.knode,
            stats=self.corner_force.stats,
            fdc_arr=self.corner_force.array,
            u_h=mat.displacement,
            cells=mat.cells,
            mask_free=self.mass.free,
            monf=monitor,
            step=step,
            time=time,
            parallel=self.mechanics,
            kernels=self.kernels,
            cache=getattr(self.corner_force, "cache", None),
        )

    def _private_corner_force(
        self, cells: CellActivity | SimpleNamespace, **options: CornerForcePairCache | None
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], dict[str, float]]:
        """Evaluate locally at zero time with fresh outputs."""
        from io import StringIO

        mat = self.material
        rows, force, stats = (
            np.zeros(mat.n_vertices),
            np.zeros(3 * mat.n_vertices),
            CornerForceState.initial_stats(),
        )
        self.kernels.corner_force_eval(
            0.0,
            cfg=mat.cfg,
            pairs=self.pairs,
            ref_coords=self.reference,
            n_verts=mat.n_vertices,
            knode=rows,
            stats=stats,
            fdc_arr=force,
            u_h=mat.displacement,
            cells=cells,
            mask_free=self.mass.free,
            monf=StringIO(),
            step=0,
            time=0.0,
            **options,
        )
        return rows, force, stats

    def stiffness(self) -> npt.NDArray[np.float64]:
        """Return private CORNER_FORCE rows at the current activity.

        The selected Python/C++ kernel is unchanged. Assemble only the
        rows, with the same owner sum as live evaluation, including the
        empty rank.
        """
        mat = self.material
        with ds.collective_phase(mat.comm, "CORNER_FORCE speculative rows"):
            rows, force, stats = self._private_corner_force(
                mat.cells, cache=getattr(self.corner_force, "cache", None)
            )
            del force, stats
        return self.mechanics.assemble_nodes(rows) if self.mechanics is not None else rows

    def removal_endpoint(
        self, activity_before: npt.ArrayLike
    ) -> tuple[npt.NDArray[np.float64], float]:
        """Return owned-element force/potential removed at the endpoint.

        The barrier is linear in element activity. Evaluate only its lost
        share, with private scratch, before relumping. The force is NOT
        cumulated: its product with the shared displacement is an
        element-local work sum. Every rank enters the failure agreement,
        including the empty master.
        """
        from types import SimpleNamespace

        mat = self.material
        with ds.collective_phase(mat.comm, "CORNER_FORCE removal endpoint"):
            delta = np.asarray(activity_before) - mat.cells.array
            if not np.all(np.isfinite(delta)) or np.any(delta < 0.0):
                raise ValueError("CORNER_FORCE removal requires finite nonincreasing activity")
            rows, force, stats = self._private_corner_force(SimpleNamespace(array=delta))
            del rows
            if (
                stats["ndegen"]
                or not np.all(np.isfinite(force))
                or not np.isfinite(stats["E_stored"])
                or stats["E_stored"] < 0.0
            ):
                raise ValueError("invalid CORNER_FORCE removal endpoint")
        return force, stats["E_stored"]

    def apply_impulse(
        self,
        velocity: npt.NDArray[np.float64],
        dt: float,
        internal_force: npt.NDArray[np.float64],
        rhs: npt.NDArray[np.float64],
        *,
        step: int,
        time: float,
        monitor: TextIO,
        momentum: MomentumAccount | None = None,
    ) -> None:
        mat = self.material
        if mat.geometry.dc_tables is None:
            raise RuntimeError("distortion impulse requires prepared reference tables")
        apply_dc_impulse(
            velocity,
            dt,
            internal_force,
            rhs,
            momentum=momentum,
            cfg=mat.cfg,
            tables=mat.geometry.dc_tables,
            state=self.dc,
            n_verts=mat.n_vertices,
            svd=self.points.svd,
            Minv_arr=self.mass.inverse,
            mlump_arr=self.mass.array,
            cells=mat.cells,
            gp_counts=mat.gp.counts,
            mat_idx_gp=mat.gp.mat_idx,
            u_h=mat.displacement,
            monf=monitor,
            step=step,
            time=time,
            energy_transfers=mat.energy_transfers,
            parallel=self.mechanics,
            kernels=self.kernels,
            **({"cell_guard": self.cell_guard} if self.cell_guard is not None else {}),
        )
