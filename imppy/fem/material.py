"""Material fields, reversible constitutive trials and accepted commits.

ConstitutiveRuntime owns the material laws. The coupled mechanical
transaction owns material removal, mass relumping and contact changes.
Without that owner, an attempted removal fails before material publication
rather than silently retaining/deleting material.
"""

from __future__ import annotations

import copy
import sys
from collections.abc import Iterator
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.constitutive.damage import damaged_pressure
from imppy.constitutive.energy import EnergyTransfers
from imppy.constitutive.kernels import select_constitutive_kernels
from imppy.constitutive.runtime import (
    ConstitutiveMemory,
    ConstitutiveRuntime,
    ConstitutiveTrial,
    DamageSetup,
    build_jc_points,
)
from imppy.fem.fields import ArrayField, as_array
from imppy.fem.gauss_points import GpLayout, GpState, GpWeights, polar_decomp_svd
from imppy.fem.runtime import (
    KinematicFields,
    KinematicPreparation,
    merge_material_hourglass_minima,
    prepare_polar_metrics,
)
from imppy.fem.transactions import CellTransactions, TransactionOutput, TransactionState
from imppy.mpi import distributed as ds
from imppy.regncontrol.runtime import DeformationMetrics

if TYPE_CHECKING:
    from mpi4py.MPI import Intracomm

    from imppy.config import Config
    from imppy.constitutive.kernels import ConstitutiveKernels
    from imppy.fem.cells import CellActivity
    from imppy.fem.forces import HourglassSnapshot
    from imppy.fem.operators import Geometry
    from imppy.regncontrol.hourglass import HourglassRuntime


class _MechanicalTransactionRequired:
    @property
    def accounting(self) -> None:
        # CellTransactions asks for full deletion owners before first
        # mutation.
        raise RuntimeError("material removal requires the coupled mass/contact transaction owner")


def _field(length: int, name: str, initial: float = 0.0) -> ArrayField:
    return ArrayField(np.full(length, initial, dtype=np.float64), name)


def _history_fields(history: GpState) -> Iterator[tuple[str, Any]]:
    for description in fields(history):
        value = getattr(history, description.name)
        if value is None:
            continue
        if isinstance(value, tuple):
            for index, item in enumerate(value):
                yield description.name + str(index), item
        else:
            yield description.name, value


def _saved_array(value: npt.NDArray[np.float64] | None) -> npt.NDArray[np.float64] | None:
    if value is None:
        return None
    result = np.array(value, copy=True)
    if not value.flags.writeable:
        result.setflags(write=False)
    return result


def _protected_output(value: npt.NDArray[np.float64]) -> bool:
    return (
        isinstance(value, np.ndarray)
        and not value.flags.writeable
        and isinstance(value.base, memoryview)
        and value.base.readonly
    )


def _output_producer(value: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Unwrap this adapter's protected views of a frozen point output."""
    while _protected_output(value):
        producer = getattr(value.base, "obj", None)
        if (
            not isinstance(producer, np.ndarray)
            or producer.flags.writeable
            or producer.dtype != value.dtype
            or producer.shape != value.shape
            or producer.strides != value.strides
        ):
            break
        value = producer
    return value


def _kinematic_output_view(value: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Protect a proven immutable prepared/polar output without a copy.

    The read-only buffer also blocks setting WRITEABLE on the returned
    view, including the Python inverse whose transpose has a writable array
    base. Generic read-only arrays still use ``_saved_array``; only the
    exact prepared inverse and the published SVD triple call this helper.
    """
    producer = _output_producer(value)
    if producer.flags.writeable:
        raise ValueError("kinematic snapshot output must be immutable")
    return np.asarray(memoryview(producer).toreadonly())


@dataclass(slots=True)
class MaterialStateAdapter:
    """Per-run material state with a reversible trial and accepted commit.

    ``advance`` performs one trial and refuses a second advance until
    accept or restore. ``accept`` delegates plastic/damage/thermal
    publication to the existing CellTransactions implementation. A caller
    may supply its complete coupled transaction, which must own this exact
    material runtime.
    """

    runtime: ConstitutiveRuntime
    geometry: Geometry
    points: DeformationMetrics
    material_transaction: CellTransactions
    _pending: bool = False
    _pending_dt: float | None = None
    _before: dict[str, Any] | None = None

    @classmethod
    def build(
        cls,
        cfg: Config,
        geometry: Geometry,
        cell_bodies: npt.ArrayLike,
        *,
        displacement: ArrayField | None = None,
        velocity: ArrayField | None = None,
        kernels: ConstitutiveKernels | None = None,
        comm: Intracomm | None = None,
        cells: CellActivity | None = None,
    ) -> MaterialStateAdapter:
        # Agree local input/allocation failures before entering the shared
        # kernel selector or transaction constructor: both contain
        # collectives.
        with ds.collective_phase(comm, "material state local setup"):
            bodies = np.asarray(cell_bodies)
            if (
                bodies.dtype.kind not in "iu"
                or bodies.shape != (geometry.n_cells,)
                or np.any((bodies != 0) & (bodies != 1))
            ):
                raise ValueError("material bodies must be one integer 0/1 label per owned cell")
            n, nv = geometry.n_gp, geometry.n_vertices
            displacement = _field(3 * nv, "u") if displacement is None else displacement
            velocity = _field(3 * nv, "v") if velocity is None else velocity
            for name, nodal in (("displacement", displacement), ("velocity", velocity)):
                array = as_array(nodal.vec)
                if (
                    array.dtype != np.float64
                    or array.shape != (3 * nv,)
                    or not array.flags.c_contiguous
                    or not array.flags.writeable
                    or not np.all(np.isfinite(array))
                ):
                    raise ValueError(
                        name + " must own a writable finite component-major float64 vector"
                    )
            point_bodies = np.repeat(bodies.astype(np.int32), geometry.gp_counts)

            def values(plate: float, bullet: float) -> npt.NDArray[np.float64]:
                return np.where(point_bodies == 0, plate, bullet).astype(np.float64)

            mask, activity = np.ones(n, dtype=bool), np.ones(n)
            mask.setflags(write=False)
            activity.setflags(write=False)
            gp = GpLayout(
                n,
                geometry.gp_counts,
                geometry.gp_offsets,
                point_bodies,
                values(cfg.properties.plate.mu, cfg.properties.bullet.mu),
                values(cfg.properties.plate.kappa, cfg.properties.bullet.kappa),
                mask,
                activity,
            )
            weights = GpWeights(geometry.weights)
            core = {
                name: _field(n, name)
                for name in (
                    "s11",
                    "s22",
                    "s33",
                    "s12",
                    "s23",
                    "s13",
                    "p",
                    "seq",
                    "eqp",
                    "damage",
                    "damage_init",
                )
            }

            def strain(prefix: str) -> tuple[ArrayField, ...]:
                return tuple(_field(n, prefix + str(i)) for i in range(6))

            temperature = _field(n, "T") if cfg.thermal.enable else None
            if temperature is not None:
                as_array(temperature.vec)[:] = values(
                    cfg.properties.plate.t_room, cfg.properties.bullet.t_room
                )
            history = GpState(
                **core,
                e=strain("e") if cfg.debug.store_strain_tensors else None,
                ep=strain("ep") if cfg.debug.store_strain_tensors else None,
                T=temperature,
            )
            if cells is None:
                from imppy.fem.cells import CellActivity

                cells = CellActivity.build(cfg, geometry)
            if (
                np.shape(cells.array) != (geometry.n_cells,)
                or not np.all(np.isfinite(cells.array))
                or np.any(cells.array < 0.0)
            ):
                raise ValueError(
                    "cell owner must match the finite nonnegative local material layout"
                )
            jc = build_jc_points(cfg, gp)
            damage = DamageSetup.build(cfg, gp, jc, weights)
            points = DeformationMetrics.build(cfg, n)
        selected = select_constitutive_kernels(cfg, comm=comm) if kernels is None else kernels
        with ds.collective_phase(comm, "material state local law"):
            material = ConstitutiveRuntime(
                cfg,
                gp,
                weights,
                history,
                jc,
                cells,
                selected,
                EnergyTransfers(),
                ConstitutiveMemory.build(cfg, n),
                KinematicFields(),
                ConstitutiveTrial(),
                damage,
                geometry,
                displacement,
                velocity,
                _field(n, "degradation", 1.0) if cfg.limits.enable_damage else None,
                nv,
                [0],
                comm,
            )
        transaction = CellTransactions(
            material,
            None,  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
            _MechanicalTransactionRequired(),  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
            velocity.vec,
            TransactionState(),
            TransactionOutput(sys.stderr),
        )
        owner = cls(material, geometry, points, transaction)
        owner.prepare_metrics()
        return owner

    @property
    def history(self) -> GpState:
        return self.runtime.history

    @property
    def cells(self) -> CellActivity:
        return self.runtime.cells

    @property
    def layout(self) -> GpLayout:
        return self.runtime.gp

    def prepare_metrics(self) -> npt.NDArray[np.float64]:
        """Use the existing kinematics/polar/rotation at current u,v."""
        material, points = self.runtime, self.points
        with ds.collective_phase(material.comm, "material geometry validation"):
            if self._pending:
                raise RuntimeError(
                    "accept or restore the existing material trial before preparing another"
                )
        # This shared owner already agrees its local work. Do not nest it
        # in a phase with local checks that can fail before peers reach its
        # MPI.
        material.prepare_kinematics(material.velocity.vec)
        with ds.collective_phase(material.comm, "material local geometric measures"):
            rotation, live = prepare_polar_metrics(
                material, points, self.geometry, polar_decomp_svd
            )
            points.collapse_minima[0] = None
            hg_material = material.hg_material[0]
            if hg_material is not None and points.svd.S[0] is not None:
                merge_material_hourglass_minima(material, points, hg_material, live)
        if material.comm is not None:
            points.J_min[0], points.sigma_min[0] = map(
                float, ds.reduce_min(material.comm, [points.J_min[0], points.sigma_min[0]])
            )
        with ds.collective_phase(material.comm, "material geometric measures update"):
            if points.rotation_prev is not None:
                material.kinematics.rotation[0] = material.kernels.rotation_increment(
                    rotation, points.rotation_prev, out=material.kinematics.rotation[0]
                )
                material.kinematics.polar[0] = rotation
                points.rotation_current[0] = rotation
        gradient: npt.NDArray[np.float64] = material.kinematics.F[0]
        return gradient

    def advance(self, dt: float) -> float:
        """Evaluate one constitutive trial over the supplied nodal fields.

        Return the material update result and retain the beforeimage until
        ``accept`` or restore. The history arrays may hold trial values
        until then. MPI callers use matching trial state and timestep on
        all ranks. Existing material points require a finite Jacobian above
        limits.j_min; regularizing an inverse does not admit an inverted
        material state.
        """
        with ds.collective_phase(self.runtime.comm, "material trial validation"):
            if self._pending:
                raise RuntimeError("material trial has already advanced; accept or restore it")
            if (
                self.runtime.cfg.regularization.hourglass_control == "material"
                and self.runtime.hg_material[0] is None
                and np.any(self.geometry.nvert == 8)
            ):
                raise RuntimeError(
                    "material-hourglass advancement requires the attached "
                    "material-hourglass controller"
                )
            dt = float(dt)
            if not np.isfinite(dt) or dt <= 0.0:
                raise ValueError("material advance requires a finite positive timestep")
            before = self.snapshot()
        try:
            self.prepare_metrics()
            with ds.collective_phase(self.runtime.comm, "material trial geometry"):
                live = self.runtime.gp.active_mask(self.runtime.cfg, self.runtime.cells)
                record = self.runtime.kinematics.preparation.record
                if record is None:
                    raise RuntimeError("material trial requires prepared kinematics")
                jacobian = record.determinant
                if np.any(
                    live & (~np.isfinite(jacobian) | (jacobian <= self.runtime.cfg.limits.j_min))
                ):
                    raise FloatingPointError(
                        "material trial requires finite positive existing-point "
                        "Jacobians above limits.j_min"
                    )
            increment = self.runtime.update(dt)
            if self.runtime.trial.nonfinite[0] is not None:
                raise FloatingPointError(self.runtime.trial.nonfinite[0])
        except Exception:
            self.restore(before)
            raise
        self._before, self._pending, self._pending_dt = before, True, dt
        return increment

    def accept(
        self,
        *,
        step: int,
        time: float,
        endpoint_time: float | None = None,
        transaction: CellTransactions | None = None,
    ) -> None:
        """Commit the pending trial and publish its accepted kinematics.

        ``time`` labels the step start and ``endpoint_time`` can supply the
        accepted clock. A coupled transaction must own this material
        runtime and its associated mechanics.
        """
        if not self._pending or self._pending_dt is None or self._before is None:
            raise RuntimeError("there is no advanced material trial to accept")
        target = self.material_transaction if transaction is None else transaction
        if target.material is not self.runtime:
            raise ValueError("the transaction does not own this material runtime")
        try:
            accepted = target.commit_constitutive_step(
                step=step, time=time, dt_step=self._pending_dt, endpoint_time=endpoint_time
            )
            if not accepted:
                raise RuntimeError(target.state.failed[0] or "material transaction refused")
            self.runtime.accept_kinematics(self.runtime.velocity.vec, commit_material=True)
            if (
                self.points.rotation_prev is not None
                and self.points.rotation_current[0] is not None
            ):
                self.points.rotation_prev[:] = self.points.rotation_current[0]
                self.points.rotation_current[0] = None
        except Exception:
            # A complete caller-supplied transaction owns rollback of its
            # mass, contact and external domains. Restore this adapter's
            # trial owners.
            self.restore(self._before)
            raise
        self._pending, self._pending_dt, self._before = False, None, None

    def cauchy_stress(
        self, point_indices: npt.NDArray[np.int64] | None = None
    ) -> npt.NDArray[np.float64]:
        """Read current point stresses as (points, 3, 3) Cauchy tensors.

        Apply point degradation to the deviator and the element mean
        degradation to tensile pressure. The caller applies cell activity
        when assembling forces or projecting a field. ``point_indices``
        selects rows in the cell-block quadrature order; None selects all.
        """
        material, history = self.runtime, self.history
        n = material.gp.n_gp
        rows = slice(None) if point_indices is None else point_indices
        result = np.zeros((n if point_indices is None else len(point_indices), 3, 3))
        for name, i, j in (
            ("s11", 0, 0),
            ("s22", 1, 1),
            ("s33", 2, 2),
            ("s12", 0, 1),
            ("s23", 1, 2),
            ("s13", 0, 2),
        ):
            result[:, i, j] = result[:, j, i] = as_array(getattr(history, name).vec)[rows]
        p = as_array(history.p.vec)
        if material.cfg.limits.enable_damage and n:
            if material.damage.blocks is None:
                raise RuntimeError("damage averaging requires an element partition")
            damage = as_array(history.damage.vec)
            result *= (1.0 - damage[rows])[:, None, None]
            p, _ = damaged_pressure(
                p, damage, material.weights.reference_weights, material.damage.blocks
            )
        result[:, np.arange(3), np.arange(3)] += p[rows][:, None]
        return result

    def energy_total(self) -> float:
        return self.runtime.energy_total()

    def energy_per_element(self) -> npt.NDArray[np.float64]:
        return self.runtime.energy_per_element()

    def _arrays(self) -> dict[str, npt.NDArray[np.float64]]:
        result = {
            "history." + name: as_array(owner.vec) for name, owner in _history_fields(self.history)
        }
        result.update(
            displacement=as_array(self.runtime.displacement.vec),
            velocity=as_array(self.runtime.velocity.vec),
            activity=self.cells.array,
        )
        for name in ("degradation",):
            owner = getattr(self.runtime, name)
            if owner is not None:
                result[name] = as_array(owner.vec)
        return result

    def snapshot(
        self,
        *,
        _transaction_beforeimage: tuple[
            CellTransactions, dict[str, dict[Any, Any] | tuple[Any, ...] | None]
        ]
        | None = None,
    ) -> dict[str, Any]:
        """Return a private material/nodal image (raw records immutable).

        The coupled solver can share copies already taken by this
        material's transaction at the same accepted endpoint. This does not
        supply the later constitutive commit's separate, post-return
        beforeimage.
        """
        material, memory, kinematics, points = (
            self.runtime,
            self.runtime.memory,
            self.runtime.kinematics,
            self.points,
        )
        arrays = self._arrays()
        shared: dict[str, Any] = {}
        transaction_image = None
        if _transaction_beforeimage is not None:
            owner, transaction_image = _transaction_beforeimage
            if owner is not self.material_transaction or owner.material is not material:
                raise ValueError("material beforeimage must belong to its attached transaction")
            shared.update(
                velocity=transaction_image["velocity"], activity=transaction_image["activity"]
            )
            if material.cfg.limits.enable_damage:
                if transaction_image["damage"] is None:
                    raise ValueError("damage history is missing from the transaction beforeimage")
                shared.update(
                    zip(
                        ("history.damage_init", "history.damage", "degradation"),
                        transaction_image["damage"],
                    )
                )
            for name, image in shared.items():
                value = arrays[name]
                if (
                    not isinstance(image, np.ndarray)
                    or image.shape != value.shape
                    or image.dtype != value.dtype
                    or np.shares_memory(image, value)
                ):
                    raise ValueError(
                        "transaction beforeimage must own independent " + name + " storage"
                    )
        preparation = kinematics.preparation
        record, inverse = preparation.record, kinematics.inverse[0]
        retained_inverse = (
            preparation.accepted
            and record is not None
            and inverse is not None
            and not inverse.flags.writeable
            and _output_producer(inverse) is record.inverse
        )
        factors = tuple(value[0] for value in (points.svd.S, points.svd.U, points.svd.Vt))
        published = points.svd_factors[0]
        retained_svd = (
            preparation.accepted
            and isinstance(published, tuple)
            and len(published) == 3
            and all(
                value is producer and value is not None and not value.flags.writeable
                for value, producer in zip(factors, published)
            )
        )
        metric_image = {
            name: _saved_array(getattr(kinematics, name)[0])
            for name in ("rotation", "polar", "J", "F")
        }
        metric_image["inverse"] = (
            _kinematic_output_view(record.inverse)
            if retained_inverse and record is not None
            else _saved_array(inverse)
        )
        return dict(
            arrays={
                name: shared[name] if name in shared else value.copy()
                for name, value in arrays.items()
            },
            memory={
                name: copy.deepcopy(getattr(memory, name))
                for name in (
                    "cpinv",
                    "w_ref",
                    "w_dev",
                    "u_plus",
                    "u_minus",
                    "stats",
                    "debug_calls",
                    "ep_rotation",
                )
            }
            | {"previous_F": memory.previous_F},
            trial={
                description.name: copy.deepcopy(getattr(material.trial, description.name))
                for description in fields(material.trial)
            },
            energy_transfers=(
                {
                    description.name: getattr(material.energy_transfers, description.name)
                    for description in fields(material.energy_transfers)
                }
                if transaction_image is None
                else transaction_image["energy_transfers"]
            ),
            thermal=(None if material.thermal is None else material.thermal.snapshot())
            if transaction_image is None
            else transaction_image["thermal"],
            kinematics=metric_image,
            preparation=KinematicPreparation.snapshot(kinematics.preparation),
            rotation=_saved_array(points.rotation_prev),
            new_rotation=_saved_array(points.rotation_current[0]),
            svd=tuple(
                _kinematic_output_view(value) if retained_svd else _saved_array(value)
                for value in factors
            ),
            minima=(points.J_min[0], points.sigma_min[0]),
            checked=points.gradient_consistency_checked[0],
            plastic_points=list(material.plastic_points),
            point_work=copy.deepcopy(material.point_work[0]),
            transaction_state=copy.deepcopy(self.material_transaction.state),
            collapse=copy.deepcopy(points.collapse_minima[0]),
            material_hg_work_corr=list(material.material_hg_work_corr),
            hg_material=(
                None
                if material.hg_material[0] is None
                else self._hg_snapshot(material.hg_material[0])
            ),
            pending=self._pending,
            pending_dt=self._pending_dt,
            before=self._before,
        )

    @staticmethod
    def _hg_snapshot(
        hg_material: HourglassRuntime,
    ) -> HourglassSnapshot:
        from imppy.fem.forces import snapshot_hourglass

        return snapshot_hourglass(hg_material)

    def restore(self, snapshot: dict[str, Any]) -> None:
        arrays = self._arrays()
        if set(arrays) != set(snapshot["arrays"]) or any(
            value.shape != arrays[name].shape or value.dtype != arrays[name].dtype
            for name, value in snapshot["arrays"].items()
        ):
            raise ValueError("snapshot belongs to a different material layout")
        for name, value in snapshot["arrays"].items():
            arrays[name][:] = value
        material, kinematics = self.runtime, self.runtime.kinematics
        for name, value in snapshot["memory"].items():
            setattr(material.memory, name, value if name == "previous_F" else copy.deepcopy(value))
        material.memory.cache = None  # Constitutive scratch owns no accepted physical state.
        for name, value in snapshot["trial"].items():
            target = getattr(material.trial, name)
            if isinstance(target, dict):
                target.clear()
                target.update(copy.deepcopy(value))
            else:
                target[:] = copy.deepcopy(value)
        for name, value in snapshot["energy_transfers"].items():
            setattr(material.energy_transfers, name, value)
        if material.thermal is not None:
            material.thermal.restore(snapshot["thermal"])
        record, accepted, _ = snapshot["preparation"]
        for name, value in snapshot["kinematics"].items():
            retained_inverse = (
                name == "inverse"
                and accepted
                and record is not None
                and _protected_output(value)
                and _output_producer(value) is record.inverse
            )
            getattr(kinematics, name)[0] = (
                _kinematic_output_view(record.inverse) if retained_inverse else _saved_array(value)
            )
        KinematicPreparation.restore(kinematics.preparation, snapshot["preparation"])
        if self.points.rotation_prev is not None:
            self.points.rotation_prev[:] = snapshot["rotation"]
        self.points.rotation_current[0] = _saved_array(snapshot["new_rotation"])
        retained_svd = accepted and all(_protected_output(value) for value in snapshot["svd"])
        for target, value in zip(
            (self.points.svd.S, self.points.svd.U, self.points.svd.Vt), snapshot["svd"]
        ):
            target[0] = _kinematic_output_view(value) if retained_svd else _saved_array(value)
        self.points.svd_factors[0] = tuple(
            target[0] for target in (self.points.svd.S, self.points.svd.U, self.points.svd.Vt)
        )
        self.points.J_min[0], self.points.sigma_min[0] = snapshot["minima"]
        self.points.gradient_consistency_checked[0] = snapshot["checked"]
        self.points.collapse_minima[0] = copy.deepcopy(snapshot["collapse"])
        material.material_hg_work_corr[:] = snapshot["material_hg_work_corr"]
        if material.hg_material[0] is not None:
            from imppy.fem.forces import restore_hourglass

            restore_hourglass(material.hg_material[0], snapshot["hg_material"])
        material.plastic_points[:] = snapshot["plastic_points"]
        material.point_work[0] = copy.deepcopy(snapshot["point_work"])
        source = snapshot["transaction_state"]
        for description in fields(source):
            target, value = (
                getattr(self.material_transaction.state, description.name),
                getattr(source, description.name),
            )
            if isinstance(target, dict):
                target.clear()
                target.update(copy.deepcopy(value))
            else:
                target[:] = copy.deepcopy(value)
        self._pending, self._pending_dt, self._before = (
            snapshot["pending"],
            snapshot["pending_dt"],
            snapshot["before"],
        )
