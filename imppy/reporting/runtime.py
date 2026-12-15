"""Accepted-state observations, impulse accounting, diagnostic summaries.

SimulationDiagnostics reads accepted state and caches setup-only exterior
faces for loaded-area reporting. CLI assessment uses detached measurements.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, fields
from functools import cache
from typing import TYPE_CHECKING, Any, NamedTuple, TextIO

import numpy as np
import numpy.typing as npt

from imppy.config import contact_ceiling_factor, passive_contact, uses_assembled_contact_step
from imppy.contact.carea import carea_parts
from imppy.fem.fields import as_array
from imppy.mpi import distributed as ds
from imppy.reporting import diagnostics as diag
from imppy.reporting import memory_report
from imppy.reporting.diagnostics import ContactObservation, EnergyObservation, ProbeObservation
from imppy.reporting.monitor import MonitorRow, ThermalObservation

if TYPE_CHECKING:
    from _typeshed import DataclassInstance
    from mpi4py.MPI import Intracomm

    from imppy.constitutive.energy import EnergyTransfers
    from imppy.constitutive.runtime import ConstitutiveRuntime
    from imppy.constitutive.thermal import AdiabaticState
    from imppy.contact.distributed.solver import DistributedContact
    from imppy.contact.runtime import ContactRuntime
    from imppy.fem.mass import NodalMass
    from imppy.mpi.distributed import MixedReduction
    from imppy.mpi.parallel import PhysicalVector
    from imppy.regncontrol.kernels import PackedImpulseRows
    from imppy.regncontrol.rigid import RigidConstraintState
    from imppy.regncontrol.runtime import EventKick, StabilityRuntime
    from imppy.regncontrol.work import DeferredWork
    from imppy.reporting.diagnostics import EqvPlastStrainProbe, PlateDispProbe, ProjectileProbe
    from imppy.reporting.monitoring import PlatePointProbe


def _native_nodal_controller(engine: DistributedContact) -> bool:
    """Check if engine is a native nodal owner lacking subphase clocks."""
    return (
        getattr(engine, "_native_boundary", None) is not None
        and getattr(getattr(getattr(engine, "cfg", None), "contact", None), "kn_mode", None)
        == "nodal"
    )


def _live_lending_record(engine: DistributedContact, stored: Mapping[str, Any]) -> dict[str, Any]:
    """Read process-wide counters once at reporting, late lending included.

    Native local_metrics already obtains a live complete record, including
    its busy-controller fallback. With no controller yet, use the same
    serializer directly; it needs no prior per-evaluation snapshot or
    stored key list.
    """
    if getattr(engine, "_native_boundary", None) is not None:
        return dict(stored)
    import importlib

    from imppy.contact.kernels import _CPP_MODULE as _CONTACT_MODULE

    extension = importlib.import_module(_CONTACT_MODULE)
    return dict(extension.contact_lending_counters())


def _contact_performance_metrics(engine: DistributedContact) -> dict[str, Any]:
    """Publish a detached report; keep controller statistics numeric."""
    metrics = dict(engine.local_metrics())
    lending = metrics.get("lending")
    configured_lending = (
        getattr(
            getattr(getattr(engine, "cfg", None), "parallel", None), "contact_core_lending", "off"
        )
        == "lend"
    )
    if (isinstance(lending, dict) and lending) or configured_lending:
        lending = _live_lending_record(engine, lending or {})
        if isinstance(lending.get("i6c"), dict):
            # the constitutive lending window's record (the contact
            # extension's, present only with
            # parallel.constitutive_core_lending = 'lend') gains the fused
            # step's dispatch counts per rank (the constitutive
            # extension's: updates, serial, chunked, asks, forks, refused,
            # unlent_refusal), read live too
            import importlib

            from imppy.constitutive.kernels import _CPP_MODULE

            lending["i6c"] = dict(
                lending["i6c"],
                constitutive=dict(importlib.import_module(_CPP_MODULE).hypo_step_lending()),
            )
        metrics["lending"] = lending
    if _native_nodal_controller(engine):
        for name in (
            "reply_seconds",
            "exchange_seconds",
            "precompute_seconds",
            "compact_seconds",
            "fields_seconds",
            "retain_seconds",
            "history_prepare_seconds",
            "slave_prepare_seconds",
            "geometry_bound_reuse_count",
            "geometry_bound_recalculation_count",
            "geometry_bound_reset_count",
        ):
            metrics[name] = None
    return metrics


def _rounded_metric(value: float | None, digits: int) -> float | None:
    return None if value is None else round(float(value), digits)


def _integer_metric(value: float | None) -> int | None:
    return None if value is None else int(value)


def _immutable_accounting_value(value: object) -> bool:
    return type(value) in (type(None), bool, int, float, complex, str, bytes) or (
        type(value) is tuple and all(_immutable_accounting_value(v) for v in value)
    )


def accounting_snapshot(
    record: DataclassInstance, *, exclude: Collection[str] = ()
) -> dict[str, Any]:
    """Detach fields before trial mutation, copying scalar tables fast.

    Nested/mixed containers retain deepcopy, including aliases and cycles
    within a field. Each field is copied independently.
    """
    result = {}
    for member in fields(record):
        if member.name in exclude:
            continue
        value = getattr(record, member.name)
        if _immutable_accounting_value(value):
            saved = value
        elif type(value) is list and all(_immutable_accounting_value(v) for v in value):
            saved = value.copy()
        elif type(value) is dict and all(
            _immutable_accounting_value(k) and _immutable_accounting_value(v)
            for k, v in value.items()
        ):
            saved = value.copy()
        else:
            saved = copy.deepcopy(value)
        result[member.name] = saved
    return result


@dataclass(slots=True)
class MomentumAccount:
    """Independent impulse balance at half-step velocity endpoints, kg m/s.

    Force impulses count physical nodal owners. Constraint impulses count
    owned element rows instead: their gradients still include blocked
    components. Pending impulses publish only after commit; rejected trials
    never enter the account. No communication occurs in the step loop.
    """

    mass: NodalMass
    initial: np.ndarray
    support: np.ndarray
    contact: np.ndarray
    pending_support: np.ndarray
    pending_contact: np.ndarray
    applied: np.ndarray = field(default_factory=lambda: np.zeros((2, 3)))
    pending_applied: np.ndarray = field(default_factory=lambda: np.zeros((2, 3)))
    scale: float = 0.0
    pending_scale: float = 0.0
    steps: int = 0

    @classmethod
    def build(cls, mass: NodalMass, velocity: npt.NDArray[np.float64]) -> MomentumAccount:
        obj = cls(
            mass, np.zeros((2, 3)), np.zeros((2, 3)), np.zeros(3), np.zeros((2, 3)), np.zeros(3)
        )
        obj.initial[:] = obj.local_momentum(velocity)
        # Sum magnitudes BEFORE reducing nodes: counter-moving bodies may
        # have zero net momentum but still incur cancellation roundoff on
        # removal.
        obj.scale = float(obj._sum(np.abs(mass.array * velocity), region="whole").sum())
        return obj

    def _sum(
        self, values: npt.NDArray[np.float64], *, region: str | None = None
    ) -> npt.NDArray[np.float64]:
        """Return owner-only component sums for just the requested region.

        Support balances and terminal momentum need both regions. Contact
        impulse needs only the projectile, and gross magnitudes only the
        whole mesh. Always read live arrays; removal never reuses a stored
        mass/mask.
        """
        nv = len(values) // 3
        values = np.asarray(values).reshape(3, nv)
        if region == "projectile":
            values = values[:, self.mass.bullet_vertices]
            if self.mass.owned is not None:
                values = np.where(
                    self.mass.owned.reshape(3, nv)[:, self.mass.bullet_vertices], values, 0.0
                )
            return values.sum(axis=1)  # type: ignore[no-any-return]
        if self.mass.owned is not None:
            values = np.where(self.mass.owned.reshape(3, nv), values, 0.0)
        whole: npt.NDArray[np.float64] = values.sum(axis=1)
        if region == "whole":
            return whole
        if region is not None:
            raise ValueError("momentum region must be whole, projectile or None")
        bullet = values[:, self.mass.bullet_vertices].sum(axis=1)
        if (
            type(whole) is np.ndarray
            and type(bullet) is np.ndarray
            and whole.shape == bullet.shape
            and not whole.dtype.hasobject
            and not bullet.dtype.hasobject
        ):
            return np.array((whole, bullet))
        return np.stack((whole, bullet))

    def local_momentum(self, velocity: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return self._sum(self.mass.array * velocity)

    def prepare(
        self,
        rhs: npt.NDArray[np.float64],
        contact: npt.NDArray[np.float64],
        *,
        dt_previous: float,
        dt: float,
        force_channels: tuple[npt.NDArray[np.float64] | None, ...] | None = None,
        event: EventKick | None = None,
    ) -> None:
        if event is not None:
            self._prepare_event(
                rhs,
                contact,
                dt_previous=dt_previous,
                dt=dt,
                force_channels=force_channels,
                event=event,
            )
            return
        h = 0.5 * (dt_previous + dt)
        self.pending_support[:] = -h * self._sum(np.where(self.mass.free, 0.0, rhs))
        self.pending_contact[:] = h * self._sum(contact, region="projectile")
        self.pending_applied.fill(0.0)
        channels = (rhs,) if force_channels is None else force_channels
        self.pending_scale = h * self._channel_magnitude(channels)

    def _prepare_event(
        self,
        rhs: npt.NDArray[np.float64],
        contact: npt.NDArray[np.float64],
        *,
        dt_previous: float,
        dt: float,
        force_channels: tuple[npt.NDArray[np.float64] | None, ...] | None,
        event: EventKick,
    ) -> None:
        """Stage a removal-event interval; publish only finite impulses."""
        if (
            event.dt != dt_previous
            or not math.isfinite(dt)
            or dt <= 0.0
            or not np.array_equal(event.mass, self.mass.array)
            or not np.array_equal(event.free, self.mass.free)
        ):
            raise RuntimeError("event impulse requires its completed interval, mass and free mask")
        if (
            np.shape(rhs) != event.rhs.shape
            or np.shape(contact) != event.contact.shape
            or np.asarray(rhs).dtype != np.dtype(float)
            or np.asarray(contact).dtype != np.dtype(float)
            or not np.all(np.isfinite(rhs))
            or not np.all(np.isfinite(contact))
        ):
            raise ValueError("invalid post-event impulse force")
        old_half, new_half = 0.5 * dt_previous, 0.5 * dt
        support = -old_half * self._sum(
            np.where(event.free, 0.0, event.rhs)
        ) - new_half * self._sum(np.where(self.mass.free, 0.0, rhs))
        contact_impulse = old_half * self._sum(
            event.contact, region="projectile"
        ) + new_half * self._sum(contact, region="projectile")
        channels: (
            tuple[npt.NDArray[np.float64] | None, ...] | tuple[npt.NDArray[np.float64], ...]
        ) = (rhs,) if force_channels is None else force_channels
        channels = tuple(channel for channel in channels if channel is not None)
        if any(
            np.shape(channel) != event.rhs.shape
            or np.asarray(channel).dtype != np.dtype(float)
            or not np.all(np.isfinite(channel))
            for channel in channels
        ):
            raise ValueError("invalid post-event impulse force channel")
        scale = old_half * event.force_scale + new_half * self._channel_magnitude(channels)
        if (
            not np.all(np.isfinite(support))
            or not np.all(np.isfinite(contact_impulse))
            or not math.isfinite(scale)
        ):
            raise FloatingPointError("event impulse exceeds finite range")
        self.pending_support[:] = support
        self.pending_contact[:] = contact_impulse
        self.pending_applied.fill(0.0)
        self.pending_scale = scale

    def _channel_magnitude(self, channels: tuple[npt.NDArray[np.float64] | None, ...]) -> float:
        """Sum channel force magnitudes in order, with nodal ownership."""
        return sum(
            float(self._sum(np.abs(channel), region="whole").sum())
            for channel in channels
            if channel is not None
        )

    def applied_impulse(self, impulse: npt.NDArray[np.float64]) -> None:
        """Add a prescribed nodal impulse (manufactured-load witnesses)."""
        self.pending_applied += self._sum(impulse)
        self.pending_scale += float(self._sum(np.abs(impulse), region="whole").sum())

    def dc_impulses(
        self,
        rows: PackedImpulseRows
        | list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], float, float]],
        multipliers: npt.NDArray[np.float64],
        inverse: npt.NDArray[np.float64],
    ) -> None:
        """Sum reaction -λg on blocked components, not velocity change."""
        from imppy.regncontrol.kernels import pack_impulse_rows

        offsets, vertices, gradients, _, _ = pack_impulse_rows(rows)
        nv = len(inverse) // 3
        impulses = np.repeat(multipliers, np.diff(offsets))[:, None] * gradients
        reaction = -impulses * (inverse.reshape(3, nv).T[vertices] == 0.0)
        support = reaction.sum(axis=0)
        self.pending_support[0] += support
        bullet = self.mass.bullet_vertices
        # With every reaction zero, both populations have the same zero
        # sum. A nonzero total rejects the shortcut; a zero total can still
        # be cancellation.
        if not (
            type(reaction) is np.ndarray
            and reaction.dtype == np.float64
            and type(bullet) is np.ndarray
            and bullet.ndim == 1
            and bullet.dtype.kind in "iu"
            and not support.any()
            and not reaction.any()
        ):
            support = reaction[np.isin(vertices, bullet)].sum(axis=0)
        self.pending_support[1] += support
        self.pending_scale += float(np.abs(impulses).sum())

    def kin_impulses(
        self, impulses: npt.NDArray[np.float64], target_inverse: npt.NDArray[np.float64]
    ) -> None:
        # KIN is serial and targets plate nodes; the bullet gets the
        # opposite.
        self.pending_support[0] -= (impulses * (target_inverse == 0.0)).sum(axis=0)
        self.pending_contact -= impulses.sum(axis=0)
        self.pending_scale += float(np.abs(impulses).sum())

    def accept(self) -> None:
        self.support += self.pending_support
        self.contact += self.pending_contact
        self.applied += self.pending_applied
        self.scale += self.pending_scale
        self.steps += 1
        self.pending_support.fill(0.0)
        self.pending_contact.fill(0.0)
        self.pending_applied.fill(0.0)
        self.pending_scale = 0.0

    def finalize(self, velocity: npt.NDArray[np.float64], *, committed: bool) -> dict[str, Any]:
        """Run one terminal momentum reduction over the lumped mass."""
        with ds.collective_phase(self.mass.comm, "terminal momentum preparation"):
            current = self.local_momentum(velocity)
            removed = np.stack((self.mass.removed[2:5], self.mass.removed[8:11]))
            data = np.r_[
                self.initial.ravel(),
                current.ravel(),
                removed.ravel(),
                self.support.ravel(),
                self.contact,
                self.scale,
                self._sum(np.abs(self.mass.array * velocity), region="whole").sum(),
                self.applied.ravel(),
            ]
        data = ds.reduce_sum(self.mass.comm, data)
        initial, current, removed, support = data[:24].reshape(4, 2, 3)
        contact = data[24:27]
        applied = data[29:35].reshape(2, 3)
        residual = current + removed - initial - support - applied
        residual[1] -= contact
        # Roundoff budget grows with accumulated impulse magnitudes and
        # kicks, not a relative error on a cancelling residual. This is an
        # arithmetic diagnostic, not a new mechanical accuracy or stability
        # tolerance.
        coefficient = 128 * np.finfo(float).eps * (self.steps + 1)
        tolerance = 0.0
        for magnitude in data[27:29]:
            if magnitude > 0.0:
                # Scale before summing: two finite impulse magnitudes can
                # overflow their sum while their roundoff budget still
                # fits. Round positive products/additions outwards,
                # including a genuine positive budget below the smallest
                # subnormal.
                term = math.nextafter(coefficient * float(magnitude), math.inf)
                tolerance = term if tolerance == 0.0 else math.nextafter(tolerance + term, math.inf)
        eligible = bool(committed)
        return dict(
            scope="numerical_lumped_inertia",
            velocity_time_level="accepted_half_step" if committed else "forensic_half_step",
            checked=eligible,
            excluded=("uncommitted_state" if not committed else None),
            initial=initial.tolist(),
            current=current.tolist(),
            removed=removed.tolist(),
            support_impulse=support.tolist(),
            bullet_contact_impulse=contact.tolist(),
            applied_impulse=applied.tolist(),
            residual=residual.tolist(),
            order=["whole_mesh", "all_bullets"],
            absolute_tolerance=float(tolerance),
            passed=bool(
                np.isfinite(data).all()
                and np.isfinite(residual).all()
                and np.isfinite(tolerance)
                and np.all(data[27:29] >= 0.0)
                and np.max(np.abs(residual)) <= tolerance
            )
            if eligible
            else None,
        )


class KineticObservation(NamedTuple):
    """Owned kinetic energies from one SUM, in joules.

    plate + bullet is the total computed with numerical inertia. orphan is
    its share on DOFs with no active element. physical uses current
    material mass instead of numerical inertia; neither is an additional
    energy term.
    """

    plate: float
    bullet: float
    orphan: float
    physical: float


class ContactAreaObservation(NamedTuple):
    """Current loaded-face area proxies [m^2] on the reference exterior.

    ANY and ALL require at least one or every vertex to carry nonzero force
    from the last contact evaluation. Owner-cell activity masks deleted
    faces; newly exposed interior faces do not join this reporting
    inventory.
    """

    bullet_any: float
    bullet_all: float
    plate_any: float
    plate_all: float


class NodalObservation(NamedTuple):
    """Nodal observations from one shared SUM; no solution history cached.

    Kinetic energies are in joules. projectile holds startup-mass means in
    (velocity_z, displacement_z, velocity_x, displacement_x) order [m/s,
    m]. displacement_norm is the displacement-vector norm [m];
    contact_areas follows ContactAreaObservation [m²]. Velocity is at its
    half-step and displacement at the accepted integer step.
    """

    kinetic_plate: float
    kinetic_bullet: float
    projectile: tuple[float, float, float, float]
    displacement_norm: float
    plate_probe_disp_z: float = float("nan")  # the plate probe's value when it rode the same SUM
    kinetic_orphan: float = float("nan")  # orphan-DOF kinetic energy in the shared SUM
    kinetic_physical: float = float("nan")  # 1/2 sum m_physical v^2 in the shared SUM
    contact_areas: tuple = (float("nan"),) * 4  # ContactAreaObservation entries of the shared SUM
    orphan_nodes: float = float(
        "nan"
    )  # contact diagnostics count; zero placeholder when its output group is disabled


class FieldObservation(NamedTuple):
    """Accepted field extrema and reference-probe strain average.

    Stress is effective von Mises stress [Pa]; plastic strain is
    dimensionless. plate_max_disp_z is the signed plate-wide z-maximum [m].
    Thermal values retain the units documented by ThermalObservation and
    the output guide.
    """

    max_eff_von_mises_stress: float
    max_eqv_plast_strain: float
    plate_max_disp_z: float
    mean_probe_eqv_plast_strain: float
    thermal: ThermalObservation | None = None


@dataclass(frozen=True, slots=True)
class FieldDiagnostics:
    """Accepted-state GP and plate observations with a shared SUM/MAX plan.

    This reads no projected fields. The PEEQ integral uses reference
    weights, not active-cell weights; extrema use existing points and plate
    nodes. No physical inputs change between this boundary and row
    formatting. Thermal channels, when enabled, share this reduction and
    failure flag.
    """

    observations: SimulationDiagnostics
    plate: PlateDispProbe
    peeq: EqvPlastStrainProbe
    reduction: MixedReduction

    @classmethod
    def build(
        cls,
        observations: SimulationDiagnostics,
        plate: PlateDispProbe,
        peeq: EqvPlastStrainProbe,
        *,
        reduction_backend: str = "mpi4py",
    ) -> FieldDiagnostics:
        comm = observations.material.comm
        with ds.collective_phase(comm, "monitor field reduction setup"):
            if peeq.prepared_integral is None or plate.comm is not comm or peeq.comm is not comm:
                raise ValueError(
                    "packed monitor fields require prepared probes on the same communicator"
                )
            thermal = observations.material.cfg.thermal.enable
            reduction = ds.MixedReduction(
                comm,
                sums=8 if thermal else 1,
                maxima=7 if thermal else 4,
                backend=reduction_backend,
            )
        return cls(observations, plate, peeq, reduction)

    def sample(self) -> FieldObservation:
        plan = self.reduction
        error = ""
        try:
            vm, eqp = self.observations.local_field_maxima()
            plan.sums[0] = self.peeq.local_numerator()
            plan.maxima[:4] = (0.0, vm, eqp, self.plate.local_max())
            if plan.sums.size > 1:
                plan.sums[1:], plan.maxima[4:] = self.observations.local_thermal_parts()
            plate_valid = np.isfinite(plan.maxima[3]) or (
                self.plate.z_dofs.size == 0 and plan.maxima[3] == -np.inf
            )
            if (
                not np.isfinite(plan.sums).all()
                or not np.isfinite(plan.maxima[:3]).all()
                or not plate_valid
            ):
                raise ValueError("non-finite monitor field measurements")
        except Exception as exc:
            if plan.comm is None:
                raise
            plan.sums.fill(0.0)
            plan.maxima.fill(0.0)
            plan.maxima[0] = 1.0
            error = f"rank {plan.comm.rank}: {type(exc).__name__}: {exc}"
        sums, maxima = ds.reduce_mixed(plan)
        if maxima[0]:
            if plan.comm is None:
                raise RuntimeError("unexpected failure flag in serial field observations")
            errors = plan.comm.allgather(error)
            ds.COMMUNICATION.mpi["allgather"] += 1
            raise RuntimeError("monitor field observation: " + "; ".join(e for e in errors if e))
        plate_max_disp_z = 0.0 if maxima[3] == -np.inf else float(maxima[3])
        return FieldObservation(
            float(maxima[1]),
            float(maxima[2]),
            plate_max_disp_z,
            self.peeq.from_numerator(float(sums[0])),
            ThermalObservation.from_reduced(sums[1:], maxima[4:]) if sums.size > 1 else None,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class MonitorSample:
    """Inputs to MonitorRow, with the same physical quantity names.

    time is accepted displacement time [s]; velocity and kinetic energy use
    the staggered half-step. accepted_dt and proposed_dt are distinct [s].
    internal_work_remainder subtracts strain-energy changes and
    bulk-viscous work from accumulated internal work. work_split_residual
    also subtracts plastic, damage, removal, thermal and material-hourglass
    work terms [J]. The projectile contact impulse is its signed
    z-component [kg m/s]. Construction performs no field reads or
    step-acceptance decisions.
    """

    observation_inc: int
    time: float
    accepted_dt: float
    proposed_dt: float
    energy: EnergyObservation
    contact: ContactObservation
    max_eff_von_mises_stress: float
    max_eqv_plast_strain: float
    mean_probe_eqv_plast_strain: float
    projectile_mean_disp_z: float
    plate_probe_disp_z: float
    projectile_mean_vel_z: float
    projectile_mean_vel_x: float
    projectile_mean_disp_x: float
    plate_max_disp_z: float
    internal_work_remainder: float
    projectile_contact_impulse_z: float
    work_split_residual: float
    orphan_nodes: float = float(
        "nan"
    )  # the row's orphan-node count (row_sums), read by contact diagnostics rows only


@dataclass(frozen=True, slots=True)
class SimulationDiagnostics:
    """Shared observation wiring, producing no mechanical energy transfers.

    Collective readers are called by every rank at the driver's existing
    observation sites. Row construction is pure and performs no
    collectives. The driver retains VTK, probe ordering, aborts and output
    cadence.
    """

    material: ConstitutiveRuntime
    mass: NodalMass
    velocity: PhysicalVector
    projectile_nodes: npt.NDArray[np.int64]
    n_vertices: int
    contact: ContactRuntime
    stability: StabilityRuntime
    rigid_constraints: RigidConstraintState
    # the named surfaces' exterior faces on this rank (setup data), built
    # at the first row that finds them: [None] until then, [False] when the
    # run has no contact topology (areas are then NaN).
    exterior: list = field(default_factory=lambda: [None], compare=False, repr=False)

    def local_kinetic(self) -> tuple[float, float]:
        return diag.ke_regions(
            self.mass.array,
            self.velocity,
            self.projectile_nodes,
            self.n_vertices,
            owned=self.mass.owned,
        )

    def local_kinetic_shares(self) -> tuple[float, float]:
        """Return this rank's orphan-dof and physical kinetic energies."""
        v = as_array(self.velocity)
        om = diag.orphan_mass(self.mass.array, self.mass.physical, self.mass.owned)
        return float(diag.orphan_kinetic(om, v)), float(
            diag.physical_kinetic(self.mass.physical, v, self.mass.owned)
        )

    def local_contact_areas(self) -> tuple[float, float, float, float]:
        """Return this rank's CAREA-equivalent sums at the row's X + u."""
        if (
            self.exterior[0] is None
        ):  # setup data only: ContactRuntime.exterior_faces makes no collective
            faces = (
                self.contact.exterior_faces() if hasattr(self.contact, "exterior_faces") else None
            )
            if faces is not None:
                self.exterior[0] = faces
            elif getattr(self.contact, "engine", None) is None:
                self.exterior[0] = (
                    False  # no topology: never; an engine without its surface yet retries next row
                )
        faces = self.exterior[0]
        if faces is None or faces is False:
            return (float("nan"),) * 4
        coords = (
            self.contact.reference_coords()
            + as_array(self.contact.displacement.vec).reshape(3, -1).T
        )
        loaded = np.any(as_array(self.contact.force).reshape(3, -1) != 0.0, axis=0)
        return carea_parts(faces, self.material.cells.array, coords, loaded)

    def local_orphan_nodes(self) -> int:
        """Count this rank's owned zero-physical-mass nodes."""
        orphan = self.mass.physical[: self.n_vertices] == 0.0
        owned = self.mass.owned
        if owned is not None:
            orphan = orphan & owned[: self.n_vertices]
        return int(np.count_nonzero(orphan))

    def row_sums(
        self, *, energy_channels: bool = True
    ) -> tuple[KineticObservation, ContactAreaObservation, int]:
        """Return the row's sums in ONE MPI SUM, debug orphan count last.

        Its zero placeholder retains the rank-uniform packet width
        otherwise; Physical/orphan kinetic energies retain their usual
        reduction entries. When energy_channels is false, omit the optional
        energy-file shares and face areas; their returned values are NaN,
        not measured zeros. The choice must be the same on every
        participating rank.
        """
        contact_diagnostics = getattr(
            getattr(getattr(self.material, "cfg", None), "output", None),
            "contact_diagnostics",
            False,
        )

        def local_sums() -> tuple[float, ...]:
            orphans = self.local_orphan_nodes() if contact_diagnostics else 0
            kinetic = self.local_kinetic()
            optional = (
                (*self.local_kinetic_shares(), *self.local_contact_areas())
                if energy_channels
                else (0.0,) * 6
            )
            return (*kinetic, *optional, orphans)

        comm = self.material.comm
        if comm is None:
            sum_values = local_sums()
        else:
            reduction_values = np.zeros(10)
            error = ""
            try:
                reduction_values[1:] = local_sums()
            except Exception as exc:
                reduction_values.fill(0.0)
                reduction_values[0] = 1.0
                error = f"rank {comm.rank}: {type(exc).__name__}: {exc}"
            values = ds.reduce_sum(comm, reduction_values)
            if values[0]:
                errors = comm.allgather(error)
                ds.COMMUNICATION.mpi["allgather"] += 1
                raise RuntimeError("kinetic/area observation: " + "; ".join(e for e in errors if e))
            sum_values = tuple(map(float, values[1:]))
        if not energy_channels:
            sum_values = (*sum_values[:2], *(float("nan"),) * 6, sum_values[8])
        return (
            KineticObservation(*sum_values[:4]),
            ContactAreaObservation(*sum_values[4:8]),
            int(sum_values[8]),
        )

    def nodal_sample(
        self,
        projectile: ProjectileProbe,
        displacement: PhysicalVector,
        probe: PlatePointProbe | None = None,
        *,
        energy_channels: bool = True,
    ) -> NodalObservation:
        """One SUM for owned kinetic energies, projectile probes and |u|^2.

        Called after cell/mass commit, before monitoring; those fields do
        not change during visualization or GP reporting. Serial uses
        individual observations. The MPI norm uses the complete vector's
        native masked product and shares its failure flag with the SUM
        terms. energy_channels controls only the optional energy-file
        shares/areas; standalone callers retain complete observations by
        default.
        """
        if self.material.comm is None:
            (kp, kb, ko, kphys), areas, orphans = self.row_sums(energy_channels=energy_channels)
            norm = getattr(displacement, "Norm", None)
            norm = norm() if norm is not None else np.linalg.norm(as_array(displacement))
            return NodalObservation(
                kp,
                kb,
                projectile.sample(),
                float(norm),
                kinetic_orphan=ko,
                kinetic_physical=kphys,
                contact_areas=tuple(areas),
                orphan_nodes=orphans,
            )
        # Local preparation shares the failure flag with complete-vector
        # products.
        with_probe = probe is not None and probe.shares_nodal_reduction
        contact_diagnostics = getattr(
            getattr(getattr(self.material, "cfg", None), "output", None),
            "contact_diagnostics",
            False,
        )

        def local_sums() -> tuple[float, ...]:
            kp, kb = self.local_kinetic()
            probe_values = (probe.local_part(),) if with_probe else ()  # type: ignore[union-attr]
            orphans = self.local_orphan_nodes() if contact_diagnostics else 0
            optional = (
                (*self.local_kinetic_shares(), *self.local_contact_areas())
                if energy_channels
                else (0.0,) * 6
            )
            return (kp, kb, *optional, orphans, *projectile.local_parts(), *probe_values)

        norm2, kp, kb, ko, kphys, ba, bl, pa, pl, on, *parts = ds.inner_products(
            self.material.comm,
            [(displacement, displacement)],
            sums=(0.0,) * (13 + int(with_probe)),
            prepare_sums=local_sums,
        )
        plate_probe_disp_z = float(parts.pop()) if with_probe else float("nan")
        if not energy_channels:
            ko = kphys = ba = bl = pa = pl = float("nan")
        return NodalObservation(
            kp,
            kb,
            projectile.from_parts(parts),
            float(np.sqrt(norm2)),
            plate_probe_disp_z,
            kinetic_orphan=float(ko),
            kinetic_physical=float(kphys),
            contact_areas=tuple(map(float, (ba, bl, pa, pl))),
            orphan_nodes=int(on),
        )

    def field_maxima(self) -> tuple[float, float]:
        vm, eqp = self.local_field_maxima()
        if self.material.comm is not None:
            vm, eqp = map(float, ds.reduce_max(self.material.comm, np.asarray([vm, eqp])))
        return vm, eqp

    def local_field_maxima(self) -> tuple[float, float]:
        mat = self.material
        h = mat.history
        stress = tuple(as_array(g.vec) for g in (h.s11, h.s22, h.s33, h.s12, h.s23, h.s13))
        vm, eqp = mat.kernels.existing_field_stats(
            mat.gp.active_mask(mat.cfg, mat.cells), stress, as_array(h.eqp.vec)
        )
        hg_material = getattr(mat, "hg_material", [None])[0]
        if hg_material is not None:
            # a promoted cell's material lives at its 8 points (its
            # centroid never flows): the field maxima are over the points
            # too, in the same local values both reductions read (no new
            # collective)
            r_vm, r_eqp = hg_material.material_field_maxima(mat)
            vm, eqp = (
                float(np.max([vm, r_vm])),
                float(np.max([eqp, r_eqp])),
            )  # a non-finite value propagates
        return vm, eqp

    def local_thermal_parts(self) -> tuple[npt.NDArray[np.float64], ...]:
        """Pack owned accepted-state points into the monitor's reduction.

        MIN(T) uses MAX(-T). An empty partition contributes -inf, not a
        fictitious zero-kelvin point. Read-only sampling never consumes
        pending trial heat.
        """
        mat = self.material
        state: AdiabaticState = mat.thermal  # type: ignore[assignment]
        activity = mat.gp.active_weights(mat.cfg, mat.cells)
        theta = state.theta()
        live = activity > 0.0
        account = state.account(activity)
        sums = np.zeros(7)
        sums[: len(account)] = account
        sums[6] = np.count_nonzero(live)
        selection: npt.NDArray[np.bool_] | slice = live
        # Reuse the point count: complete/empty populations need only
        # views. Partial activity retains compact arrays for the three
        # extrema.
        if (
            type(state.temperature) is np.ndarray
            and type(theta) is np.ndarray
            and state.temperature.dtype == theta.dtype == np.float64
            and state.temperature.shape == theta.shape == live.shape
        ):
            if sums[6] == live.size:
                selection = slice(None)
            elif not sums[6]:
                selection = slice(0)
        T = state.temperature[selection]
        maxima = np.array(
            [
                -np.min(T, initial=np.inf),
                np.max(T, initial=-np.inf),
                np.max(theta[selection], initial=0.0),
            ]
        )
        if not np.isfinite(sums).all() or (T.size and not np.isfinite(maxima).all()):
            raise ValueError("non-finite thermal monitor measurements")
        return sums, maxima

    def thermal_sample(self) -> ThermalObservation | None:
        if not self.material.cfg.thermal.enable:
            return None
        if self.material.comm is not None:
            raise RuntimeError("MPI thermal observations must use the packed monitor fields")
        return ThermalObservation.from_reduced(*self.local_thermal_parts())

    def energy(
        self,
        strain_energy: float,
        internal_work: float,
        internal_work_remainder: float,
        plate_kinetic_energy: float,
        projectile_kinetic_energy: float,
    ) -> EnergyObservation:
        energy_transfers = self.material.energy_transfers
        work_split_residual = (
            internal_work_remainder
            - energy_transfers.plastic
            - energy_transfers.damage
            - energy_transfers.removed_internal
            - energy_transfers.thermal_exchange
        )
        # the named channel, as work.residual() subtracts it (the same
        # operation order): the residual inside accounted_energy is the
        # work_split_residual column's, and the channel enters
        # accounted_energy as its own term (zero in every other mode)
        material_hg_work_corr = getattr(self.material, "material_hg_work_corr", [0.0])[0]
        if material_hg_work_corr:
            work_split_residual = work_split_residual - material_hg_work_corr
        return EnergyObservation(
            *diag.energy_diagnostics(
                strain_energy,
                internal_work,
                energy_transfers.plastic,
                energy_transfers.damage,
                energy_transfers.fric,
                energy_transfers.visc,
                energy_transfers.damp,
                energy_transfers.artif
                + energy_transfers.dc
                + energy_transfers.kc
                + energy_transfers.corner_force,
                energy_transfers.removed_internal,
                energy_transfers.removed_kinetic,
                plate_kinetic_energy,
                projectile_kinetic_energy,
                work_split_residual=work_split_residual,
                thermal_exchange=energy_transfers.thermal_exchange,
                material_hg_work_corr=material_hg_work_corr,
                removed_contact=energy_transfers.removed_contact,
            )
        )

    def contact_observation(self) -> ContactObservation:
        """Read the last contact diagnostics without evaluating contact."""
        return ContactObservation(*diag.contact_diagnostics(self.contact.accounting.last_diag))

    def monitor_row(
        self,
        *,
        observation_inc: int,
        time: float,
        accepted_dt: float,
        proposed_dt: float,
        energy: EnergyObservation,
        contact: ContactObservation,
        max_eff_von_mises_stress: float,
        max_eqv_plast_strain: float,
        probes: ProbeObservation,
        work: DeferredWork,
        projectile_contact_impulse_z: float,
        contact_diag: Mapping[str, Any] | None = None,
        initial: bool = False,
        thermal: ThermalObservation | None = None,
        orphan_nodes: float = float("nan"),
    ) -> MonitorRow:
        """Compose observed groups; keep sampling order and time levels."""
        return self.row(
            MonitorSample(
                observation_inc=observation_inc,
                time=time,
                accepted_dt=accepted_dt,
                proposed_dt=proposed_dt,
                energy=energy,
                contact=contact,
                max_eff_von_mises_stress=max_eff_von_mises_stress,
                max_eqv_plast_strain=max_eqv_plast_strain,
                mean_probe_eqv_plast_strain=probes.mean_probe_eqv_plast_strain,
                projectile_mean_disp_z=probes.projectile_mean_disp_z,
                plate_probe_disp_z=probes.plate_probe_disp_z,
                projectile_mean_vel_z=probes.projectile_mean_vel_z,
                projectile_mean_vel_x=probes.projectile_mean_vel_x,
                projectile_mean_disp_x=probes.projectile_mean_disp_x,
                plate_max_disp_z=probes.plate_max_disp_z,
                internal_work_remainder=work.balance,
                projectile_contact_impulse_z=projectile_contact_impulse_z,
                work_split_residual=work.residual(),
                orphan_nodes=orphan_nodes,
            ),
            contact_diag=contact_diag,
            initial=initial,
            thermal=thermal,
        )

    def rebuild_closed(self) -> int:
        """Global pair closures from accepted surface rebuilds.

        Read the distributed owner record when present, otherwise the
        serial topology record; no eroding inventory means zero.
        """
        contact = self.contact
        if contact.engine is not None and contact.engine.surface is not None:
            return int(contact.engine.surface_events["pairs_closed"])
        if contact.topo.adjacency is not None:
            return int(contact.topo.surface_events["pairs_closed"])
        return 0

    def row(
        self,
        sample: MonitorSample,
        *,
        contact_diag: Mapping[str, Any] | None = None,
        initial: bool = False,
        thermal: ThermalObservation | None = None,
    ) -> MonitorRow:
        """Format mechanical observation and optional thermal extension.

        Initial zero/sentinel columns are explicit; terminal values must be
        sampled only after the driver completes its deferred work flushes.
        Omitted contact diagnostics use the defaults of an empty mapping.
        """
        contact_diag = {} if contact_diag is None else contact_diag
        observation, energy, contact = sample, sample.energy, sample.contact
        totals, energy_transfers = self.contact.accounting, self.material.energy_transfers
        dc, corner_force = self.stability.dc_state, self.stability.corner_force_state.stats
        cfg = self.material.cfg
        if cfg.thermal.enable != (thermal is not None):
            raise ValueError("monitor thermal measurements must match the enabled output schema")
        passive_values = None
        if passive_contact(cfg.contact):
            if initial:
                passive_values = (0.0, 0.0)
            else:
                passive_values = (
                    float(contact_diag.get("offset_max", 0.0)),
                    float(contact_diag.get("contact_area_node", 0.0)),
                )
        return MonitorRow(
            observation_inc=observation.observation_inc,
            time=observation.time,
            accepted_dt=observation.accepted_dt,
            proposed_dt=observation.proposed_dt,
            kinetic_energy=energy.kinetic_energy,
            internal_work=energy.internal_work,
            accounted_energy=energy.accounted_energy,
            strain_energy=energy.strain_energy,
            plast_work=energy.plast_work,
            friction_dissip=energy.friction_dissip,
            viscous_dissip=energy.viscous_dissip,
            numerical_work=energy.numerical_work,
            algorithmic_contact_area=contact.algorithmic_contact_area,
            active_pair_count=contact.active_pair_count,
            max_penetration=contact.max_penetration,
            max_nominal_traction=contact.max_nominal_traction,
            max_eff_von_mises_stress=observation.max_eff_von_mises_stress,
            max_eqv_plast_strain=observation.max_eqv_plast_strain,
            mean_probe_eqv_plast_strain=observation.mean_probe_eqv_plast_strain,
            projectile_mean_disp_z=observation.projectile_mean_disp_z,
            plate_probe_disp_z=observation.plate_probe_disp_z,
            projectile_mean_vel_z=observation.projectile_mean_vel_z,
            stored_contact_energy=contact.stored_contact_energy,
            total_from_internal_work=energy.total_from_internal_work,
            internal_work_remainder=observation.internal_work_remainder,
            projectile_contact_impulse_z=observation.projectile_contact_impulse_z,
            released_contact_energy=0.0 if initial else totals.contact_ae_dissip,
            contact_damping_work=0.0 if initial else energy_transfers.damp,
            projectile_mean_vel_x=observation.projectile_mean_vel_x,
            projectile_mean_disp_x=observation.projectile_mean_disp_x,
            plate_max_disp_z=observation.plate_max_disp_z,
            work_split_residual=observation.work_split_residual,
            accounted_energy_with_contact_storage=energy.accounted_energy
            + contact.stored_contact_energy,
            contact_onset_penetration_sum=0.0 if initial else totals.overlap_acc_cum,
            positive_penetration_onset_count=(0 if initial else totals.overlap_acc_n_cum),
            traction_cap_count=(0 if initial else contact_diag.get("n_trac_capped", 0)),
            penetration_warning_count=(0 if initial else contact_diag.get("n_pen_warn", 0)),
            contact_pair_dt=(
                1e9
                if initial
                else float(contact_diag.get("dt_pair_min", 1e9))
                * (1.0 if uses_assembled_contact_step(cfg) else contact_ceiling_factor(cfg))
            ),
            distortion_control_work=0.0 if initial else energy_transfers.dc,
            active_distortion_control_count=0 if initial else dc.active_count[0],
            corner_force_work=0.0 if initial else energy_transfers.corner_force,
            active_corner_pair_count=0 if initial else corner_force["n_pairs_step"],
            coupled_constr_dt_viol_count=0 if initial else corner_force["dtviol"],
            coupled_constr_dt_cap_count=0 if initial else corner_force["dtcap"],
            corner_force_outside_face_count=0 if initial else corner_force["footout"],
            run_max_corner_bary_l1_norm=0.0 if initial else corner_force["wmax_pre"],
            released_tang_contact_energy=0.0 if initial else totals.et_flush_cum,
            rigid_projection_energy_loss=0.0 if initial else self.rigid_constraints.dissipation,
            contact_discrete_work_corr=totals.weight_remark_cum
            + totals.onset_weight_cum
            - totals.area_remark_cum,
            thermal=thermal,
            # the committed channel, the value the residual subtracts
            # (replicated: booked from a SUM)
            material_hg_work_corr=(
                float(getattr(self.material, "material_hg_work_corr", [0.0])[0])
                if cfg.regularization.hourglass_control == "material"
                else None
            ),
            # (PASSIVE) the row's largest offset among the admitted pairs
            # (published under a passive flag) and the engaged pairs' node
            # measures (contact_area_node)
            passive=passive_values,
            # the extended contact diagnostics counters as booked
            # (cumulative, global), the rebuild closures and the row's
            # orphan-node count (CONTACT_DIAG_MONITOR_SCHEMA's order);
            # integers as int, the '' format prints no '.0'
            contact_diagnostics=(
                (
                    float(totals.trunc_abs_cum),
                    int(totals.deact_overlap_cum),
                    int(totals.deact_overlap_passive_cum),
                    int(totals.sep_events_cum),
                    self.rebuild_closed(),
                    int(observation.orphan_nodes),
                )
                if cfg.output.contact_diagnostics
                else None
            ),
        )


def record_corner_force_observation(
    *,
    enabled: bool,
    stats: dict,
    energy_transfers: EnergyTransfers,
    time: float,
    monitor: TextIO | None,
) -> None:
    """Record the corner-force energy margin; add no physical work."""
    if enabled and (
        stats["n_pairs_max"] > 0
        or energy_transfers.corner_force != 0.0
        or stats.get("E_removed", 0.0) != 0.0
    ):
        margin = energy_transfers.corner_force - stats["E_stored"] - stats.get("E_removed", 0.0)
        if math.isfinite(margin):
            stats["np_min"] = min(stats["np_min"], margin)
        else:
            stats["np_nonfinite"] = True
        if monitor is not None:
            monitor.write(
                f"# CORNER_FORCE t={time:.6e} "
                f"corner_force_work={energy_transfers.corner_force:.6e} "
                f"E_corner_force_stored={stats['E_stored']:.6e} "
                f"E_corner_force_removed={stats.get('E_removed', 0.0):.6e} "
                f"corner_force_energy_margin={margin:.6e}\n"
            )


def communication_summary(
    rows: Sequence[tuple[int, Mapping[str, Mapping[str, int]]]], completed_steps: int
) -> dict[str, Any]:
    """Report each rank's counts without equating calls with barriers.

    Run-normalized rates include startup and measurement collection. They
    are not a measurement of one typical loop iteration; a zero-step run
    has no rate.
    """
    steps = int(completed_steps)
    if steps < 0:
        raise ValueError("completed step count must be nonnegative")
    ranks: list[dict[str, Any]] = [
        dict(rank=int(rank), **{key: dict(counts[key]) for key in ("services", "mpi")})
        for rank, counts in rows
    ]
    rates = (
        None
        if steps == 0
        else [
            dict(
                rank=row["rank"],
                **{
                    key: {name: count / steps for name, count in row[key].items()}
                    for key in ("services", "mpi")
                },
            )
            for row in ranks
        ]
    )
    return dict(
        schema=1,
        completed_steps=steps,
        scope="execution startup through terminal measurement collection; excludes performance "
        "handover and later exit communication",
        coverage=dict(
            services="selected distributed-service entries, including nested calls and no-ops; "
            "may overlap explicit MPI counts",
            mpi="explicit mpi4py calls; Isend/Irecv counted only after Waitall completion; "
            "method names distinguish object and buffer APIs",
            excluded="MPI calls inside third-party runtimes and transport-internal messages",
        ),
        per_rank=ranks,
        per_completed_step=rates,
    )


LEND_GATES = (
    "reclaim_violations",
    "release_anomalies",
    "offer_anomalies",
    "items_ungranted",
    "cpu_mismatch",
    "fp_mismatch",
    "pin_failures",
    "main_off_core",
    "zero_slots_taken",
    "inbox_overflow",
    "join_wait_timeouts_lost",
    "zero_at_release",
    "late_appends",
    "stale_pushes",
    "wake_off_home",
)
# node-wide balances, each must be 0: every reservation appended, every
# append released (sums over ranks)
LEND_BALANCES = (("pushes", "reserved"), ("appends", "reserved"), ("released", "reserved"))


def lend_bin_upper_us(index: int) -> float:
    """Return a worker start-delay bin's upper edge in microseconds."""
    if index >= 63:
        return float("inf")
    e, f = divmod(index, 4)
    if e >= 2:
        return 2.0**e * (1 + (f + 1) / 4)
    return {0: 2.0, 4: 3.0, 6: 4.0}.get(index, 4.0)


def lend_bin_lower_us(index: int) -> float:
    """Return a worker start-delay bin's lower edge in microseconds."""
    e, f = divmod(index, 4)
    if e >= 2:
        return 2.0**e * (1 + f / 4)
    return {0: 0.0, 4: 2.0, 6: 3.0}.get(index, 0.0)


def lend_start_quantile_us(bins: Sequence[int], q: float, lower: bool = False) -> float:
    """Return a bound of the q-quantile of the start delays in `bins`."""
    total = sum(bins)
    if not total:
        return float("nan")
    running = 0
    for index, count in enumerate(bins):
        running += count
        if running >= q * total:
            return lend_bin_lower_us(index) if lower else lend_bin_upper_us(index)
    return float("inf")


LEND_WAKE_GATE_MIN_REGIONS = 50  # a class with fewer regions is reported only


def lend_ramp_us(bins: Sequence[int], q: float) -> tuple[float, float] | None:
    """Return the q-quantile bounds (lower, upper) of a ramp histogram."""
    if not bins or not sum(bins):
        return None
    return lend_start_quantile_us(bins, q, lower=True), lend_start_quantile_us(bins, q)


def _pooled_lending_bins(
    lend: Sequence[Mapping[str, Any]], key: str, group: int | None = None
) -> list[int]:
    """Pool 64 integer bins from detached, unchanged rank metrics.

    Decode bin zero in rank order before reusing the histogram rows. This
    retains the first rank-ordered failure when several input rows are
    malformed. Ramp histograms require all 64 entries; start-delay groups
    may be partial.
    """
    missing: Sequence[Any] = (0,) * 64 if group is None else ((),) * 4
    rows, first = [], 0
    for record in lend:
        if group is not None and not record:
            continue
        bins = record.get(key) or missing
        row = bins if group is None else bins[group]
        if group is None or len(row):
            first += int(row[0])
        rows.append(row)

    if group is None:
        return [first] + [sum(int(row[b]) for row in rows) for b in range(1, 64)]
    return [first] + [sum(int(row[b]) for row in rows if b < len(row)) for b in range(1, 64)]


def _lending_ramp_text(bins: Sequence[int]) -> str:
    """Format the ramp count and each required quantile bound once."""
    median = lend_ramp_us(bins, 0.5)
    if median is None:
        return "n 0"
    p90 = lend_start_quantile_us(bins, 0.9)
    return f"n {sum(bins)} median in [{median[0]:.1f}, {median[1]:.1f}] us, p90 <= {p90:.1f} us"


def lending_report_lines(
    rows: Sequence[
        tuple[
            int,
            Mapping[str, float],
            int,
            Mapping[str, Mapping[str, int]],
            Mapping[str, Any],
            Mapping[str, float | str | None] | None,
        ]
    ],
) -> list[str]:
    """Format detached rank lending metrics; never modify or refresh them.

    Report node-wide balances, team joins, pooled ramp/start-delay bounds
    and per-borrower means. For locality classes with at least 50 regions,
    the wake gate compares the p90 upper bound to ten times the median
    lower bound. Memoized totals live for this report only.
    """
    lend = [r[4].get("lending") or {} for r in rows]
    if not any(lend):
        return []

    @cache
    def total(key: str) -> int:
        return sum(int(lent.get(key, 0) or 0) for lent in lend)

    busy = total("worker_busy_ns")
    lines = [
        "[contact-lend] lending windows "
        + str(sorted({int(r[4].get("lend_windows", 0) or 0) for r in rows}))
        + "; gates summed over ranks (each must be 0): "
        + ", ".join(f"{g} {total(g)}" for g in LEND_GATES)
        + "; balances (each must be 0): "
        + ", ".join(f"{a} - {b} {total(a) - total(b)}" for a, b in LEND_BALANCES)
        + "; joined workers' CPU / busy wall "
        f"{total('worker_cpu_ns') / busy if busy else float('nan'):.4f}"
        + f"; tid re-creations {total('tid_mismatch')}; sleep timeouts {total('sleep_timeouts')}"
        + f"; cyclic tag rollovers {total('sequence_wraps')}"
    ]
    requests = total("requests")
    if requests:
        first = _pooled_lending_bins(lend, "ramp_first_bins")
        full = _pooled_lending_bins(lend, "ramp_full_bins")
        lines.append(
            f"[contact-lend] joins: requests {requests}, regions joined {total('regions_joined')} "
            f"(J {total('regions_joined') / requests:.3f}), full {total('regions_full')}, short "
            f"{total('regions_short')} ({total('regions_short') / requests:.3f}), mean peak grant "
            f"{total('granted') / requests:.2f} of {total('requested') / requests:.2f} "
            "wanted; pushes "
            f"{total('pushes')}, raced {total('raced')}, scans {total('scans')}, stale "
            "asks skipped "
            f"{total('stale_skips')}; reported: slot_spins {total('slot_spins')}, close_waits_long "
            f"{total('close_waits_long')}, join_wait_timeouts_slow "
            f"{total('join_wait_timeouts_slow')}, "
            f"joins_declined_at_close {total('joins_declined_at_close')}, zero_item_joins "
            f"{total('zero_item_joins')}; ramp from the ask: to the first join "
            f"{_lending_ramp_text(first)}; to the full "
            f"team {_lending_ramp_text(full)}; work per lending window "
            f"{total('work_ns') / max(total('work_windows'), 1) / 1e3:.1f} us (summed over ranks)"
        )
    classes = ("same CCX", "same NUMA", "same socket", "other socket")
    pooled = []
    for k, name in enumerate(classes):
        count = sum(int((lent.get("start_count") or [0] * 4)[k]) for lent in lend if lent)
        regions = sum(int((lent.get("start_regions") or [0] * 4)[k]) for lent in lend if lent)
        mean = (
            sum(int((lent.get("start_ns_sum") or [0] * 4)[k]) for lent in lend if lent)
            / count
            / 1e3
            if count
            else None
        )
        bins = _pooled_lending_bins(lend, "start_bins", group=k)
        if not count:
            pooled.append(f"{name} regions {regions} n 0")
            continue
        median, p90 = (
            lend_start_quantile_us(bins, 0.5, lower=True),
            lend_start_quantile_us(bins, 0.9),
        )
        gate = (
            f"reported, not gated (< {int(LEND_WAKE_GATE_MIN_REGIONS)} regions)"
            if regions < LEND_WAKE_GATE_MIN_REGIONS
            else "wake gate " + ("PASS" if p90 <= 10 * median else "FAIL")
        )
        pooled.append(
            f"{name} regions {regions} n {count} mean {mean:.1f} us median >= {median:.1f} us "
            f"p90 <= {p90:.1f} us: {gate}"
        )
    lines.append(
        "[contact-lend] worker start delay (push to first item) by class, pooled over "
        "borrowers (p90 <= 10 x "
        "median per class): " + "; ".join(pooled)
    )
    borrowers = [
        (r[0], lent) for r, lent in zip(rows, lend) if int(lent.get("regions", 0) or 0) > 0
    ]
    lines.append(
        "[contact-lend] per borrowing rank (rank, regions, regions joined, regions short,"
        " requests, joined "
        "members, reservations, mean start delay us by class same CCX / NUMA / socket / other): "
        + str(
            [
                (
                    rank,
                    int(lent["regions"]),
                    int(lent.get("regions_joined", 0)),
                    int(lent.get("regions_short", 0)),
                    int(lent.get("requests", 0)),
                    int(lent.get("granted", 0)),
                    int(lent.get("reserved", 0)),
                    [
                        round(s / c / 1e3, 1) if c else None
                        for s, c in zip(
                            lent.get("start_ns_sum", [0] * 4), lent.get("start_count", [0] * 4)
                        )
                    ],
                )
                for rank, lent in borrowers
            ]
        )
    )
    return lines


def _performance_summary(
    rows: Sequence[
        tuple[
            int,
            Mapping[str, float],
            int,
            Mapping[str, Mapping[str, int]],
            Mapping[str, Any] | None,
            Mapping[str, float | str | None] | None,
        ]
    ],
    step: int,
) -> dict[str, Any]:
    """Build a detached root summary in rank and block order."""
    block_names = tuple(rows[0][1])
    timings = {}
    for block in block_names:
        values = [r[1][block] for r in rows]
        timings[block] = {
            "min": float(min(values)),
            "mean": float(sum(values) / len(values)),
            "max": float(max(values)),
            "per_rank": [float(x) for x in values],
        }
        workers = [float(r[1][block]) for r in rows if r[0] != 0]
        timings[block]["workers"] = dict(
            min=min(workers), mean=sum(workers) / len(workers), max=max(workers)
        )
        timings[block]["master_s"] = float(rows[0][1][block])
    communication = communication_summary([(r[0], r[3]) for r in rows], step)
    summary = {
        "timing_s": timings,
        "plastic_points_per_rank": [int(r[2]) for r in rows],
        "plastic_count_definition": "Per-step flowing-point events, not unique points, Newton "
        "iterations, or a standalone cost estimate.",
        "wait_timing": {
            "measured": False,
            "reason": "No timing-only barriers; collective latency is included in block times, "
            "not separately measured.",
        },
        "communication": communication,
        "contact_per_rank": [r[4] for r in rows],
        "contact_timing_scope": "Native scopes overlap. Null denotes an unmeasured subscope or "
        "unavailable cache aggregate. Phase work is wall time inside phase lambdas only; "
        "owner query replies and other work outside them are excluded.",
    }
    return summary


def _print_contact_performance(
    rows: Sequence[
        tuple[
            int,
            Mapping[str, float],
            int,
            Mapping[str, Mapping[str, int]],
            Mapping[str, Any],
            Mapping[str, float | str | None] | None,
        ]
    ],
) -> None:
    """Render contact scopes, counters and optional lending lines."""
    print(
        "[contact-partition] owned faces / slaves / peak ghost vertices by rank: "
        + str(
            [(r[4]["owned_faces"], r[4]["owned_slaves"], r[4]["ghost_vertices_peak"]) for r in rows]
        )
    )
    # Native totals include endpoints evaluated inside cell commit.
    # These overlapping scopes do not partition the outer contact block.
    print(
        "[contact-stages] cumulative ordinary+commit endpoints, overlapping scopes; per rank: "
        "wall s (search | exchange | law | assembly), compute-only s "
        "(tracked selection | law), MPI s (inside the transaction's calls): "
        + str(
            [
                (
                    r[0],
                    round(float(r[4].get("search_seconds", 0.0)), 1),
                    _rounded_metric(r[4].get("exchange_seconds", 0.0), 1),
                    round(float(r[4].get("law_seconds", 0.0)), 1),
                    round(float(r[4].get("assembly_seconds", 0.0)), 1),
                    round(float(r[4].get("tracked_compute_seconds", 0.0)), 2),
                    round(float(r[4].get("law_compute_seconds", 0.0)), 2),
                    round(float(r[4].get("mpi_seconds", 0.0)), 1),
                )
                for r in rows
            ]
        )
    )
    # inside the law kernel: the operator's own stage clocks and the
    # candidates it judged
    print(
        "[contact-law] per rank: candidates handed to the engine, s in candidate "
        "selection+features | law engine | endpoint: "
        + str(
            [
                (
                    r[0],
                    int(r[4].get("law_candidates", 0)),
                    *[
                        round(float(x), 2)
                        for x in (list(r[4].get("law_stage_seconds", [])) + [0.0] * 5)[2:5]
                    ],
                )
                for r in rows
            ]
        )
    )
    print(
        "[contact-local] per rank: s in owner geometry preparation+bounds+packing | "
        "compact views | field preparation | "
        "retained topology | query replies | owner features | history support | slave "
        "field buffers: "
        + str(
            [
                (
                    r[0],
                    *[
                        _rounded_metric(r[4].get(k, 0.0), 2)
                        for k in (
                            "precompute_seconds",
                            "compact_seconds",
                            "fields_seconds",
                            "retain_seconds",
                            "reply_seconds",
                            "features_seconds",
                            "history_prepare_seconds",
                            "slave_prepare_seconds",
                        )
                    ],
                )
                for r in rows
            ]
        )
    )
    print(
        "[contact-scope] None denotes unmeasured subscopes/cache aggregates; phase work "
        "excludes owner query replies and other work outside phase lambdas"
    )
    print(
        "[contact-accounting] per rank: wall s inside phase lambdas (partial scope) | "
        "Python wrapper (marshal + publish): "
        + str(
            [
                (
                    r[0],
                    round(float(r[4].get("phase_work_seconds", 0.0)), 2),
                    round(float(r[4].get("wrapper_seconds", 0.0)), 2),
                )
                for r in rows
            ]
        )
    )
    # the phase labels that hold the own work, on the rank that spent the
    # most inside them
    _heavy = max(rows, key=lambda r: float(r[4].get("phase_work_seconds", 0.0)))
    _by_label = sorted(
        (dict(_heavy[4].get("phase_work_by_label", {}) or {})).items(), key=lambda kv: -kv[1]
    )[:10]
    print(
        f"[contact-phases] rank {_heavy[0]}: own-work seconds by phase label (top 10): "
        + str([(label, round(float(sec), 2)) for label, sec in _by_label])
    )
    print(
        "[contact-search] per rank: tracked calls / fallback calls / fallback queries / "
        "geometry bounds reused / recomputed: "
        + str(
            [
                (
                    r[0],
                    int(r[4].get("tracked_calls", 0)),
                    int(r[4].get("fallback_calls", 0)),
                    int(r[4].get("fallback_queries", 0)),
                    _integer_metric(r[4].get("geometry_bound_reuse_count", 0)),
                    _integer_metric(r[4].get("geometry_bound_recalculation_count", 0)),
                )
                for r in rows
            ]
        )
    )
    # only with parallel.contact_reply_threads > 1: a team smaller than
    # requested is a runtime clamp
    _reply = [
        (
            r[0],
            int(r[4].get("reply_regions", 0) or 0),
            int(r[4].get("reply_team_peak", 0) or 0),
            int(r[4].get("reply_team_short", 0) or 0),
        )
        for r in rows
        if r[4].get("reply_regions", 0)
    ]
    if _reply:
        print(
            "[contact-reply] threaded owner-reply regions per rank (rank, regions, "
            "OpenMP team peak, "
            "regions with a smaller team): " + str(_reply)
        )
    # lend-only core lending: the agreed windows, the gates (each must be
    # 0), the workers' CPU over busy wall, start delays by locality class,
    # and per borrowing rank its regions and grants
    for _line in lending_report_lines(rows):
        print(_line)


def collect_performance(
    *,
    comm: Intracomm | None,
    timing: Mapping[str, float],
    plastic_points: Sequence[int],
    engine: DistributedContact | None,
    counts: dict[Any, Any],
    rank_rows: list[Any],
    step: int,
    memory: dict[str, float | str | None] | None = None,
) -> None:
    """Collect performance, optionally; not called by the CLI.

    Direct callers provide local timings and optional RunMemory.finish
    facts. MPI callers must enter collectively; rank zero assembles the
    summary, broadcasts it into counts['measured'] and prints timing/memory
    lines. The CLI's run_status has no distributed performance section.
    This helper makes no continuation decision.
    """
    from imppy.output import collective_io

    rank = 0 if comm is None else comm.rank
    if comm is None:
        # Same named work blocks in serial and MPI; wall time includes
        # setup.
        print("[timing] seconds over the run: " + ", ".join(f"{b} {timing[b]:.3f}" for b in timing))
        if memory is not None:
            print(memory_report.evaluate([memory])["line"])
    if comm is not None:
        # Small rank summaries only: block times, point counts and exchange
        # counters. Physical fields are not gathered for performance
        # reporting.
        payload = collective_io(
            comm,
            "performance preparation",
            lambda: (
                int(rank),
                dict(timing),
                int(plastic_points[0]),
                ds.COMMUNICATION.snapshot(),
                _contact_performance_metrics(engine) if engine is not None else None,
                memory,
            ),
        )
        rows: list[
            tuple[
                int,
                dict[str, float],
                int,
                dict[str, dict[str, int]],
                dict[str, Any] | None,
                dict[str, float | str | None] | None,
            ]
        ] = comm.gather(payload, root=0)  # type: ignore[assignment]
        ds.COMMUNICATION.mpi["gather"] += 1

        def summarize() -> dict[str, Any]:
            if any((row[4] is not None) != (engine is not None) for row in rows):
                raise ValueError("ranks disagree on contact performance availability")
            summary = _performance_summary(rows, step)
            timings, communication = summary["timing_s"], summary["communication"]
            print(
                "[rank-timing] seconds over the run, min | mean | max over workers; "
                "master separately (no elements)"
            )
            for block in timings:
                workers = timings[block]["workers"]
                print(
                    f"  {block!s:<10} {workers['min']:8.3f} | {workers['mean']:8.3f} | "
                    f"{workers['max']:8.3f}; master {timings[block]['master_s']:.3f}"
                )
            print(
                "[rank-timing] wait time is not measured separately; block times include "
                "communication"
            )
            print(
                "[rank-stats] plastic points over the run per rank: "
                f"{summary['plastic_points_per_rank']}"
            )
            if engine is not None:
                _print_contact_performance(rows)  # type: ignore[arg-type]
            print(
                "[communication] completed explicit MPI calls per rank: "
                + str([sum(r["mpi"].values()) for r in communication["per_rank"]])
                + "; includes setup/stepping/measurements, excludes native-internal MPI; "
                "not synchronization counts"
            )
            if all(r[5] is not None for r in rows):
                summary["memory"] = memory_report.evaluate([r[5] for r in rows])  # type: ignore[misc]
                print(summary["memory"]["line"])
            return summary

        summary = collective_io(comm, "performance summary", summarize, root_only=True)
        if engine is not None:
            ghost_peak, received_bytes, faces, slaves = collective_io(
                comm,
                "performance contact counts",
                lambda: (
                    float(engine.stats.ghost_vertices_peak),
                    float(engine.stats.received_bytes),
                    engine.part.global_faces,
                    engine.part.global_slaves,
                ),
            )
            counts["contact_ghost_vertices_peak_sum"] = int(ds.reduce_sum(comm, ghost_peak))
            counts["contact_exchange_bytes"] = int(ds.reduce_sum(comm, received_bytes))
            counts["contact_master_faces"] = faces
            counts["contact_slaves"] = slaves
        else:
            for name in (
                "contact_ghost_vertices_peak_sum",
                "contact_exchange_bytes",
                "contact_master_faces",
                "contact_slaves",
            ):
                counts[name] = None
        counts["ranks_detail"] = rank_rows
        counts["measured"] = comm.bcast(summary, root=0)
        ds.COMMUNICATION.mpi["bcast"] += 1
