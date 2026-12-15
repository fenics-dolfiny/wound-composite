"""Internal and stabilization force assembly from material/damping laws.

All returned forces are local cell partials. ``internal`` has the positive
internal-force convention; ``strain_rate_viscosity`` and ``hourglass``
enter the momentum right hand side with a plus sign. MPI publication
belongs to the driver.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.constitutive.damage import damaged_pressure
from imppy.fem.damping import DampingTables, _spatial_gradient, _velocity_gradient
from imppy.fem.fields import ArrayField, as_array
from imppy.fem.operators import assemble_piola, internal_force
from imppy.mpi import distributed as ds
from imppy.regncontrol.hourglass import HourglassRuntime, flow_stress
from imppy.regncontrol.kernels import select_regncontrol_kernels
from imppy.regncontrol.work import NumericalWork

if TYPE_CHECKING:
    from typing import TypedDict

    from mpi4py.MPI import Intracomm

    from imppy.config import Config
    from imppy.constitutive.kernels import ConstitutiveKernels
    from imppy.fem.assembly import CompiledAssembly
    from imppy.fem.damping import PreparedDampingRows
    from imppy.fem.gauss_points import GpWeights
    from imppy.fem.mass import NodalMass
    from imppy.fem.material import MaterialStateAdapter
    from imppy.fem.operators import Geometry
    from imppy.fem.runtime import PreparedKinematics
    from imppy.geometry.mesh import GmshMesh
    from imppy.regncontrol.distributed import DistributedRegnControl
    from imppy.regncontrol.kernels import RegnControlKernels
    from imppy.regncontrol.work import NumericalDissipation

    class _PhysicalInputs(TypedDict, total=False):
        dt: float
        flow_stress: npt.NDArray[np.float64]
        damage: npt.NDArray[np.float64] | None

    class HourglassSnapshot(TypedDict):
        groups: list[dict[str, Any]]
        physical: npt.NDArray[np.float64]
        viscous: npt.NDArray[np.float64] | None

    class ForceSnapshot(TypedDict):
        hourglass: HourglassSnapshot | None
        stretch: npt.NDArray[np.float64] | None
        fallbacks: list[int] | None
        powers: dict[str, float | None]
        numerical: tuple[list[float], list[float]]


def _native_force_operator(
    kernels: ConstitutiveKernels, geometry: Geometry
) -> Callable[..., npt.NDArray[np.float64]] | None:
    """Return the native table operator only for its supported layout."""
    operator: Callable[..., npt.NDArray[np.float64]] | None = getattr(
        kernels, "table_internal_force", None
    )
    if (
        kernels.name == "cpp"
        and callable(operator)
        and geometry.elverts.shape == (geometry.n_cells, 8)
        and geometry.gradN.shape == (geometry.n_gp, 8, 3)
    ):
        return operator
    return None


@dataclass(frozen=True, slots=True)
class ForceEvaluation:
    internal: np.ndarray
    strain_rate_viscosity: np.ndarray | None
    hourglass: np.ndarray | None
    bulk_power: float | None
    strain_rate_viscosity_power: float | None
    hourglass_power: tuple[float, float] | None


def snapshot_hourglass(
    owner: HourglassRuntime,
) -> HourglassSnapshot:
    """Copy evolving amplitudes/point state; keep immutable law owners."""
    groups = []
    for group in owner.groups:
        evolving: dict[str, Any] = {
            key: copy.deepcopy(group[key])
            for key in ("S", "scale", "stored", "viscous_state", "cache")
            if key in group
        }
        runtime = group.get("runtime")
        if runtime is not None:
            evolving["point_runtime"] = copy.deepcopy((runtime.state, runtime.trial, runtime.kin))
        groups.append(evolving)
    return dict(
        groups=groups,
        physical=owner.physical_local.copy(),
        viscous=None if owner.viscous_work_local is None else owner.viscous_work_local.copy(),
    )


def restore_hourglass(owner: HourglassRuntime, snapshot: HourglassSnapshot | None) -> None:
    if snapshot is None or len(owner.groups) != len(snapshot["groups"]):
        raise ValueError("hourglass checkpoint belongs to another cell layout")
    for group, saved in zip(owner.groups, snapshot["groups"]):
        for key in ("S", "scale", "stored", "viscous_state", "cache"):
            if key in saved:
                group[key] = copy.deepcopy(saved[key])
            elif key in group:
                del group[key]
        if "point_runtime" in saved:
            runtime = group["runtime"]
            if runtime is None:
                raise ValueError("material hourglass checkpoint requires an attached runtime")
            runtime.state, runtime.trial, runtime.kin = copy.deepcopy(saved["point_runtime"])
    owner.physical_local[:] = snapshot["physical"]
    if owner.viscous_work_local is not None:
        if snapshot["viscous"] is None:
            raise ValueError("physical hourglass checkpoint lacks viscous work")
        owner.viscous_work_local[:] = snapshot["viscous"]


class ForceAssembler:
    """Evaluate local material, viscous and hourglass force contributions.

    Native kernels scatter cached reference tables directly. With a
    physical mesh, Python assembly uses DOLFINx forms for standard/higher
    integration. One-point cells and direct array callers use the table
    operator. Every route returns local physical-node partials; the driver
    sums shared nodes.
    """

    bulk_rate_cap = 1e30  # Overflow guard, not an acoustic rate cap.

    def __init__(
        self,
        material: MaterialStateAdapter,
        *,
        mechanics: DistributedRegnControl | None = None,
        kernels: RegnControlKernels | None = None,
    ) -> None:
        self.material = material
        self.cfg = cfg = material.runtime.cfg
        self.geometry = geometry = material.geometry
        self.mechanics = mechanics
        self.kernels = (
            select_regncontrol_kernels(cfg, comm=material.runtime.comm)
            if kernels is None
            else kernels
        )
        self.hourglass = None
        self.damping_tables = None
        self.bulk_stretch = None
        self.bulk_stretch_fallbacks = [0] if cfg.regularization.enable_bulk_visc else None
        self._powers: dict[str, float | None] = {}
        r = cfg.regularization
        if r.enable_bulk_visc or r.enable_strain_rate_viscosity:
            labels = material.runtime.gp.mat_idx
            props = cfg.properties
            constants = np.column_stack(
                (
                    np.where(labels == 0, props.plate.rho, props.bullet.rho),
                    np.where(labels == 0, props.plate.c_wave, props.bullet.c_wave),
                    np.abs(geometry.reference_jacobian) ** (1.0 / 3.0),
                )
            )
            constants.setflags(write=False)
            self.constants = constants
            if r.enable_bulk_visc:
                self.bulk_stretch = ArrayField(np.ones(geometry.n_gp), "bulk_stretch")
            self.damping_tables = DampingTables(
                cfg,
                material.runtime.kinematics.preparation,
                material.runtime.displacement,
                material.runtime.velocity,
                constants,
                material.runtime.gp,
                material.cells,
                self.bulk_rate_cap,
                self.bulk_stretch,
            )
        if r.hourglass_control != "off":
            if cfg.model.irs_order != 0 or np.any(geometry.gp_counts != 1):
                raise ValueError(
                    "hourglass control requires the original one-point uniform-gradient layout"
                )
            import basix

            corners = {
                n: np.asarray(basix.geometry(getattr(basix.CellType, kind)))
                for kind, n in (("tetrahedron", 4), ("prism", 6), ("hexahedron", 8))
                if np.any(geometry.nvert == n)
            }
            props = cfg.properties
            self.hourglass = HourglassRuntime.build(
                elverts=geometry.elverts,
                nvert=geometry.nvert,
                gradN=geometry.gradN,
                offsets=geometry.gp_offsets,
                weights=material.runtime.weights.reference_weights,
                mat_idx_el=material.runtime.gp.mat_idx[geometry.gp_offsets[:-1]],
                reference_coordinates=geometry.reference_coordinates,
                corners_by_ndof=corners,
                rho_c_by_body={
                    0: props.plate.rho * props.plate.c_p,
                    1: props.bullet.rho * props.bullet.c_p,
                },
                mode=r.hourglass_control,
                shear_modulus=material.runtime.gp.mu,
                bulk_modulus=material.runtime.gp.kappa,
                rigid_bullet=cfg.scenario.rigid_bullet,
                kernels=self.kernels,
            )
            if r.hourglass_control == "material":
                if (
                    self.hourglass.attach_material(
                        law=material.runtime.law,
                        damage=material.runtime.damage,
                        weights=material.runtime.weights.reference_weights,
                        min_failed_points=cfg.limits.element_deletion_min_failed_points,
                    )
                    is not None
                ):
                    material.runtime.hg_material[0] = self.hourglass
                material.runtime.trial.damage_stats.setdefault(
                    "cum_material_hg_damage_deleted_cell_count", 0
                )
        self.numerical = NumericalWork(
            cfg, material.runtime.energy_transfers, self, None, None, material.runtime.comm
        )
        self.fem_assembly: CompiledAssembly | None = None

    def prepare_assembly(self) -> None:
        """Bind FEM forms only when the selected route needs them."""
        mat, geometry = self.material.runtime, self.geometry
        mesh = getattr(mat.displacement, "mesh", None)
        comm = getattr(mesh, "comm", getattr(mat, "comm", None))
        with ds.collective_phase(comm, "force assembly selection", max_count=3) as route:
            pending = (
                self.fem_assembly is None
                and mesh is not None
                and self.cfg.model.irs_order in (1, 2)
            )
            route[0], route[1] = float(pending), float(not pending)
            if pending and mesh is not None:
                from imppy.fem.quadrature import integration_rules

                rules = integration_rules(mesh.batches, self.cfg.model.irs_order)
                route[2] = float(_native_force_operator(mat.kernels, geometry) is None)
        if not route[0]:
            return
        if route[1] or mesh is None:
            raise ValueError("compiled force setup readiness differs across ranks")
        from imppy.fem.assembly import CompiledAssembly, _validate_force_geometry

        if not route[2]:
            # The native loop never consumes these forms. Retain the old
            # mesh/rule/layout refusal checks without allocating FEM
            # owners.
            _validate_force_geometry(mesh, geometry, rules)
            return
        self.fem_assembly = CompiledAssembly(mesh, geometry, rules)

    @classmethod
    def build(
        cls,
        cfg: Config,
        material: MaterialStateAdapter,
        *,
        mechanics: DistributedRegnControl | None = None,
        kernels: RegnControlKernels | None = None,
    ) -> ForceAssembler:
        if cfg is not material.runtime.cfg:
            raise ValueError("force and material owners must share the resolved configuration")
        return cls(material, mechanics=mechanics, kernels=kernels)

    def refresh_bulk_stretch(self, singular_values: npt.NDArray[np.float64]) -> None:
        if self.bulk_stretch is None:
            return
        target = as_array(self.bulk_stretch.vec)
        if singular_values is None:
            target[:] = 1.0
            self.bulk_stretch_fallbacks[0] += 1
            print(
                "[bulk visc] polar SVD unavailable: reference length used at every point "
                f"(fallback #{self.bulk_stretch_fallbacks[0]})"
            )
        elif np.shape(singular_values) != (len(target), 3):
            raise ValueError("bulk stretch does not match the material point layout")
        else:
            target[:] = singular_values[:, -1]

    def _record(self) -> PreparedKinematics:
        mat = self.material.runtime
        return mat.kinematics.preparation.force_state(
            as_array(mat.displacement.vec), as_array(mat.velocity.vec), self.geometry
        )

    def _viscous_contributions(
        self, record: PreparedKinematics, native: bool, stress: npt.NDArray[np.float64] | None
    ) -> tuple[
        npt.NDArray[np.float64] | None, npt.NDArray[np.float64] | None, float | None, float | None
    ]:
        """Compute viscosity forces/powers; add bulk pressure to stress.

        Native assembly receives the pressure separately. Force-rate
        arithmetic stays independent of the damping bounds and material
        objective rates.
        """
        mat, geometry, r = self.material.runtime, self.geometry, self.cfg.regularization
        strain_rate_viscosity = pressure = None
        bulk_power = strain_rate_viscosity_power = None
        activity = mat.gp.active_weights(self.cfg, mat.cells)
        live = activity > 0.0
        if r.enable_bulk_visc or r.enable_strain_rate_viscosity:
            # Use raw, uncapped spatial rates for the constitutive power.
            # Build them from the force inverse, retaining its signed
            # floor; material objective-rate/spin policies do not modify
            # this stress.
            jac = np.where(live, record.determinant, 1.0)
            denominator = np.maximum(np.abs(jac), self.cfg.limits.j_inv_min)
            if r.enable_strain_rate_viscosity:
                cof = np.where(live[:, None, None], record.cofactor, 0.0)
                matrix = (
                    np.where(jac > 0.0, 1.0, -1.0)[:, None, None] * cof / denominator[:, None, None]
                )
                velocity = as_array(mat.velocity.vec).reshape(3, geometry.n_vertices)
                gradient = _velocity_gradient(
                    velocity, geometry.elverts[geometry.gp2el], geometry.gradN
                )
                spatial = _spatial_gradient(gradient, matrix)
                symmetric = 0.5 * (spatial + spatial.transpose(0, 2, 1))
                trace = np.trace(symmetric, axis1=1, axis2=2)
            else:
                # This is the prepared FORCE rate, not the material's
                # capped or objective-rate trace. Its inverse floor/sign
                # and ordered contraction are also used by the existing
                # table assembler.
                diagonal = record.force_diagonal
                if diagonal is None:
                    raise RuntimeError("bulk force requires accepted prepared diagonal rates")
                trace = np.where(live, (diagonal[:, 0] + diagonal[:, 1]) + diagonal[:, 2], 0.0)
            volume = np.where(jac > 0.0, 1.0, -1.0) * denominator
            rho, wave, length = self.constants.T
            if r.enable_bulk_visc:
                if self.bulk_stretch is None:
                    raise RuntimeError("bulk viscosity requires the prepared stretch field")
                clipped = np.clip(trace, -self.bulk_rate_cap, self.bulk_rate_cap)
                bulk_length = length * as_array(self.bulk_stretch.vec)
                pressure = rho * (
                    r.bv_b1 * wave * bulk_length * clipped
                    + r.bv_b2
                    * r.bv_b2
                    * bulk_length
                    * bulk_length
                    * np.abs(clipped)
                    * clipped
                    * (trace < 0.0)
                )
                pressure = np.where(live, pressure, 0.0)
                if not native:
                    if stress is None:
                        raise RuntimeError(
                            "bulk pressure requires a stress field for Python assembly"
                        )
                    stress[:, np.arange(3), np.arange(3)] += pressure[:, None]
                bulk_power = float(
                    np.sum(mat.weights.reference_weights * activity * volume * pressure * trace)
                )
            if r.enable_strain_rate_viscosity:
                deviator = symmetric - trace[:, None, None] * np.eye(3) / 3.0
                magnitude = np.sqrt(np.einsum("gij,gij->g", deviator, deviator))
                # The resisting viscous stress enters the RHS independently
                # of damage.
                q = (rho * r.strain_rate_c1 * length * wave * np.maximum(-trace, 0.0))[
                    :, None, None
                ] * np.eye(3)
                q -= (rho * r.strain_rate_c2 * length * length * magnitude)[
                    :, None, None
                ] * deviator
                q = np.where(live[:, None, None], q, 0.0)
                native_piola = getattr(mat.kernels, "table_piola_scatter", None)
                if native and callable(native_piola):
                    strain_rate_viscosity = native_piola(
                        geometry.elverts,
                        geometry.gp_offsets,
                        geometry.gradN,
                        geometry.weights,
                        mat.cells.array,
                        q @ record.cofactor,
                        geometry.n_vertices,
                    )
                else:
                    strain_rate_viscosity = assemble_piola(
                        geometry, q @ record.cofactor, activity=mat.cells.array
                    )
                strain_rate_viscosity_power = float(
                    np.sum(
                        mat.weights.reference_weights
                        * activity
                        * volume
                        * -np.einsum("gij,gij->g", q, symmetric)
                    )
                )
        return pressure, strain_rate_viscosity, bulk_power, strain_rate_viscosity_power

    def _assemble_internal(
        self,
        record: PreparedKinematics,
        native_force: Callable[..., npt.NDArray[np.float64]] | None,
        stress: npt.NDArray[np.float64] | None,
        pressure: npt.NDArray[np.float64] | None,
    ) -> npt.NDArray[np.float64]:
        """Assemble positive internal force, keeping damage averaging."""
        mat, geometry = self.material.runtime, self.geometry
        if native_force is not None:
            p = as_array(mat.history.p.vec)
            damage = mean = None
            if self.cfg.limits.enable_damage and geometry.n_gp:
                damage = as_array(mat.history.damage.vec)
                # Recompute from CURRENT D with the original helper,
                # including its admission and reduction. Do not assume
                # stored means are coherent after external edits, rigid
                # resets or restoration.
                if mat.damage.blocks is None:
                    raise RuntimeError("damage averaging requires an element partition")
                _, mean = damaged_pressure(
                    p, damage, mat.weights.reference_weights, mat.damage.blocks
                )
            internal = native_force(
                geometry.elverts,
                geometry.gp_offsets,
                geometry.gradN,
                geometry.weights,
                mat.cells.array,
                record.cofactor,
                *(
                    as_array(getattr(mat.history, name).vec)
                    for name in ("s11", "s22", "s33", "s12", "s23", "s13")
                ),
                p,
                damage,
                mean,
                pressure,
                geometry.n_vertices,
            )
        else:
            if stress is None:
                raise RuntimeError("Python assembly requires the stress field")
            internal = internal_force(
                geometry,
                as_array(mat.displacement.vec),
                stress,
                activity=mat.cells.array,
                prepared_cofactor=record.cofactor,
                assembler=self.fem_assembly,
            )
        return internal

    def _hourglass_contribution(
        self, record: PreparedKinematics, internal: npt.NDArray[np.float64], dt: float
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64] | None, tuple[float, float] | None]:
        """Advance physical control once; add material control to force.

        Material point history advances in the constitutive commit, not
        here. The viscous/physical force keeps its separate momentum-RHS
        sign.
        """
        mat = self.material.runtime
        hg_force = hg_power = None
        if self.hourglass is not None:
            arguments: _PhysicalInputs = {}
            if self.hourglass.mode == "physical":
                strength = flow_stress(
                    [
                        as_array(getattr(mat.history, name).vec)
                        for name in ("s11", "s22", "s33", "s12", "s23", "s13")
                    ],
                    as_array(mat.history.eqp.vec),
                    mat.law,
                    mat.theta_star(),
                )
                if self.cfg.scenario.rigid_bullet:
                    strength = np.where(mat.gp.mat_idx == 1, np.inf, strength)
                if self.cfg.scenario.taylor:
                    strength = np.where(mat.gp.mat_idx == 0, np.inf, strength)
                arguments = dict(
                    dt=dt,
                    flow_stress=strength,
                    damage=as_array(mat.history.damage.vec)
                    if self.cfg.limits.enable_damage
                    else None,
                )
            hg_force, total, bullet = self.hourglass.force(
                as_array(mat.displacement.vec),
                as_array(mat.velocity.vec),
                mat.cells.array,
                **arguments,
            )
            hg_power = (total, bullet)
            if self.hourglass.mode == "material":
                internal += self.hourglass.material_force(
                    as_array(mat.displacement.vec),
                    mat.cells.array,
                    record,
                    as_array(mat.history.p.vec),
                )
        return internal, hg_force, hg_power

    def evaluate(self, dt: float = 0.0, *, step: int = 0, time: float = 0.0) -> ForceEvaluation:
        """Evaluate one accepted force level; physical hourglass closes dt.

        ``dt`` is the elapsed interval since the preceding accepted level,
        zero at startup. The physical hourglass owner advances once here;
        the material route's point state advances only in the material
        commit.
        """
        mat = self.material.runtime
        record = self._record()
        self.refresh_bulk_stretch(self.material.points.svd.S[0])
        # Native fusion changes only how the same damaged Cauchy/Piola
        # force is assembled. Python bundles and other layouts keep their
        # assembly path.
        native_force = _native_force_operator(mat.kernels, self.geometry)
        stress = None if native_force is not None else self.material.cauchy_stress()
        pressure, strain_rate_viscosity, bulk_power, strain_rate_viscosity_power = (
            self._viscous_contributions(record, native_force is not None, stress)
        )
        internal = self._assemble_internal(record, native_force, stress, pressure)
        internal, hg_force, hg_power = self._hourglass_contribution(record, internal, dt)
        self._powers = {"bulk": bulk_power, "strain_rate_viscosity": strain_rate_viscosity_power}
        for value in (internal, strain_rate_viscosity, hg_force):
            if value is not None and not np.all(np.isfinite(value)):
                raise FloatingPointError("assembled force contribution is nonfinite")
        return ForceEvaluation(
            internal,
            strain_rate_viscosity,
            hg_force,
            bulk_power,
            strain_rate_viscosity_power,
            hg_power,
        )

    def integrate_power(
        self,
        channel: str,
        mesh: GmshMesh | None = None,
        measure: object = None,
        comm: Intracomm | None = None,
    ) -> float:
        if channel not in self._powers:
            raise RuntimeError("force power requested before a successful force evaluation")
        value = self._powers[channel]
        return float(ds.reduce_sum(comm, 0.0 if value is None else value))

    def record_dissipation(
        self, dt: float, evaluation: ForceEvaluation, bulk_power: float | None = None
    ) -> NumericalDissipation:
        """Record the coming step's numerical powers.

        bulk_power is this evaluation's global bulk power when the closing
        of the preceding interval already reduced it.
        """
        return self.numerical.integrate_step(
            dt,
            bulk_power=bulk_power,
            bulk_power_local=evaluation.bulk_power,
            hourglass_power_local=evaluation.hourglass_power,
        )

    def record_physical_hourglass(self) -> None:
        if self.hourglass is not None and self.hourglass.mode == "physical":
            if self.hourglass.viscous_work_local is None:
                raise RuntimeError("missing viscous work for physical hourglass control")
            self.numerical.record_hourglass_interval(
                self.hourglass.physical_local, self.hourglass.viscous_work_local
            )

    def damping_rows(
        self,
        geometry: Geometry | None = None,
        weights: GpWeights | None = None,
        kernels: RegnControlKernels | None = None,
        n_vertices: int | None = None,
        *,
        reference: bool = False,
        local_rows: PreparedDampingRows | None = None,
    ) -> npt.NDArray[np.float64]:
        geometry = self.geometry if geometry is None else geometry
        weights = self.material.runtime.weights if weights is None else weights
        kernels = self.kernels if kernels is None else kernels
        nv = geometry.n_vertices if n_vertices is None else n_vertices
        rows = (
            np.zeros(nv)
            if self.damping_tables is None
            else self.damping_tables.local_rows(geometry, weights, kernels, nv, prepared=local_rows)
        )
        if self.hourglass is not None:
            rows = rows + self.hourglass.damping_rows(
                as_array(self.material.runtime.displacement.vec), self.material.cells.array
            )
        return rows

    def geometric_rows(
        self,
        geometry: Geometry | None = None,
        weights: GpWeights | None = None,
        kernels: RegnControlKernels | None = None,
        n_vertices: int | None = None,
        *,
        reference: bool = False,
        damping_rows: list[PreparedDampingRows | None] | None = None,
    ) -> tuple[npt.NDArray[np.float64], ...]:
        geometry = self.geometry if geometry is None else geometry
        nv = geometry.n_vertices if n_vertices is None else n_vertices
        if self.damping_tables is None:
            return np.zeros(nv), np.array([0.0, 0.0, 0.0, -np.inf])
        return self.damping_tables.geometric_rows(
            geometry,
            self.material.runtime.weights if weights is None else weights,
            self.kernels if kernels is None else kernels,
            nv,
            damping_rows=damping_rows,
        )

    def damping_rate(
        self,
        geometry: Geometry,
        weights: GpWeights,
        mass: NodalMass,
        kernels: RegnControlKernels,
        *,
        reference: bool = False,
        local_rows: PreparedDampingRows | None = None,
    ) -> float:
        comm = self.material.runtime.comm
        with ds.collective_phase(comm, "numerical damping rows"):
            rows = self.damping_rows(
                geometry, weights, kernels, geometry.n_vertices, local_rows=local_rows
            )
        if self.mechanics is not None:
            rows = self.mechanics.assemble_nodes(rows)
        inverse = np.where(mass.free, mass.inverse, 0.0).reshape(3, geometry.n_vertices).max(axis=0)
        with np.errstate(over="ignore", invalid="ignore"):
            value = float(np.max(rows * inverse, initial=0.0))
        # MPI MAX is not a NaN propagation contract. Retain the
        # explicit invalid-to-infinity failure lane before the shared MAX.
        if not np.isfinite(value) or value < 0.0:
            value = np.inf
        value = float(ds.reduce_max(comm, value))
        if not np.isfinite(value) or value < 0.0:
            raise FloatingPointError("non-finite numerical damping bound")
        return value

    def hourglass_rows(self) -> npt.NDArray[np.float64]:
        if self.hourglass is None:
            return np.zeros(self.geometry.n_vertices)
        mat = self.material.runtime
        return self.hourglass.stiffness_rows(
            as_array(mat.displacement.vec),
            mat.cells.array,
            damage=as_array(mat.history.damage.vec) if self.cfg.limits.enable_damage else None,
            record=mat.kinematics.preparation.record,
        )

    def snapshot(self) -> ForceSnapshot:
        return dict(
            hourglass=None if self.hourglass is None else snapshot_hourglass(self.hourglass),
            stretch=None if self.bulk_stretch is None else as_array(self.bulk_stretch.vec).copy(),
            fallbacks=None
            if self.bulk_stretch_fallbacks is None
            else list(self.bulk_stretch_fallbacks),
            powers=dict(self._powers),
            numerical=(
                list(self.numerical.hourglass_total),
                list(self.numerical.hourglass_physical),
            ),
        )

    def restore(self, saved: ForceSnapshot) -> None:
        if self.hourglass is not None:
            restore_hourglass(self.hourglass, saved["hourglass"])
        if self.bulk_stretch is not None:
            if (
                self.bulk_stretch_fallbacks is None
                or saved["stretch"] is None
                or saved["fallbacks"] is None
            ):
                raise ValueError("bulk viscosity checkpoint lacks stretch or fallback counts")
            as_array(self.bulk_stretch.vec)[:] = saved["stretch"]
            self.bulk_stretch_fallbacks[:] = saved["fallbacks"]
        self._powers = dict(saved["powers"])
        self.numerical.hourglass_total[:] = saved["numerical"][0]
        self.numerical.hourglass_physical[:] = saved["numerical"][1]
