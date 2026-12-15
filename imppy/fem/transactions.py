"""Accepted cell-state transactions: material failure, element removal.

The driver stages a collapse verdict, evaluates a constitutive trial, and
only then calls commit. This coordinator computes removed energy, relumps
mass, updates contact and stability, and restores its owners on
computational commit failure. It is not a rollback of the preceding
velocity/constitutive trial.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, TextIO

import numpy as np
import numpy.typing as npt

from imppy.constitutive.damage import D_COMPLETE, failed_points
from imppy.fem.active_cells import delete_failed_elements
from imppy.fem.fields import as_array
from imppy.fem.fold_certificate import proven_fold, proven_threshold
from imppy.fem.kinematics import cofactor3, det3_closed, gp_gradients
from imppy.fem.mass_policy import MassPolicy
from imppy.fem.operators import internal_force
from imppy.fem.runtime import KinematicPreparation
from imppy.mpi import distributed as ds
from imppy.mpi.distributed import collective_phase
from imppy.regncontrol.body_policy import body_mask
from imppy.reporting import (
    event_timers as _event_timers,
)  # output-only per-event timers; ACTIVE None = off

if TYPE_CHECKING:
    from typing import TypedDict

    from imppy.constitutive.damage import DamageResult
    from imppy.constitutive.runtime import ConstitutiveRuntime
    from imppy.constitutive.thermal import AdiabaticState, ThermalProposal
    from imppy.contact.record import ContactRecord
    from imppy.contact.runtime import ContactRuntime, InactiveTopology
    from imppy.contact.setup import ContactTopology
    from imppy.contact.state import ContactState
    from imppy.contact.topology import ContactTopologyInterval
    from imppy.contact.work import ContactAccounting
    from imppy.fem.admissibility import CellAdmissibility
    from imppy.fem.fields import ArrayVector
    from imppy.fem.mass import NodalMass
    from imppy.fem.runtime import ElementMeasures
    from imppy.mpi.parallel import PhysicalVector
    from imppy.regncontrol.distortion import DistortionRuntime
    from imppy.regncontrol.hourglass import HourglassRuntime
    from imppy.regncontrol.hourglass_material import MaterialHourglass
    from imppy.regncontrol.runtime import EventKick, NodalDynamics, StabilityRuntime
    from imppy.regncontrol.work import DeferredWork
    from imppy.reporting.event_timers import EventTimers

    _HourglassState = dict[str, npt.NDArray[Any]]
    _HourglassReferences = tuple[MaterialHourglass, _HourglassState, _HourglassState | None]

    class _MotionOptions(TypedDict, total=False):
        joint_removal: npt.NDArray[np.bool_]
        capture: Callable[..., EventKick]


def _all_finite(values: npt.NDArray[np.float64]) -> bool:
    """Return np.all(np.isfinite(values)) from the array's two extrema.

    Two SIMD passes and no boolean temporary; an empty part (the master
    holds no points) is finite.
    """
    return values.size == 0 or bool(np.isfinite(values.min()) and np.isfinite(values.max()))


def _finite_accumulation(previous: float, increment: float, channel: str) -> float:
    """Add one scalar account without publishing a nonfinite total.

    Individual finite increments do not guarantee a representable
    accumulated energy or mass. Transaction callers restore all owners on
    this failure.
    """
    total = previous + increment
    if not math.isfinite(total):
        raise FloatingPointError(f"nonfinite accumulated {channel}")
    return total


def _reduce_survivor_minima(
    material: ConstitutiveRuntime,
    survivors: npt.NDArray[np.bool_],
    local_minima: tuple[float | None, ...],
) -> tuple[float | None, ...]:
    """Agree stretch/J minima, neutralizing empty workers.

    Callers agree local preparation. The count SUM precedes the two-value
    MIN.
    """
    count = material.sum(np.count_nonzero(survivors))
    minima = ds.reduce_min(
        material.comm, np.asarray([np.inf if value is None else value for value in local_minima])
    )
    return tuple(map(float, minima)) if count else (None, None)


@dataclass(frozen=True, slots=True)
class ConstitutiveVerdict:
    """Constitutive completion flags after rank agreement.

    The driver chooses which failure to report first. max_dep is None when
    verdict_from_counts reconstructs flags from the commit reduction, where
    the plastic-increment maximum is not part of the reduced data.
    """

    max_dep: float | None
    nonfinite: bool
    constraint_failed: bool
    eqp_crossing: bool
    fields_bad: bool


@dataclass(frozen=True, slots=True)
class TransactionState:
    """Removal staging and accepted removal accounts shared by the solver.

    One-item lists keep stable references while their entries are replaced.
    staged, geometric and bullet_folds hold owned-cell masks; survivors
    holds optional (stretch, det F) minima after those cells are excluded.
    committed_energy is the saved cell energy used by numerical removal;
    committed_points is consumed once by the accepted-step energy reader.
    erosion holds counters and physical removed-mass shares [kg]. New
    mutable fields need a defined lifetime and matching snapshot/restore
    coverage. Freezing this record fixes bindings, not the contained state.
    """

    point_to_element: list[npt.NDArray[np.intp] | None] = field(default_factory=lambda: [None])
    staged: list[npt.NDArray[np.bool_] | None] = field(default_factory=lambda: [None])
    # the staged cells' rank-local left-endpoint work 1/2 f_L.du of their
    # last interval, (collapse, geometric), taken at staging while the left
    # force's stress is still the current one
    staged_work: list[npt.NDArray[np.float64] | None] = field(default_factory=lambda: [None])
    geometric: list[npt.NDArray[np.bool_] | None] = field(default_factory=lambda: [None])
    geometric_joint: list[bool] = field(default_factory=lambda: [False])
    survivors: list[tuple[float | None, ...] | None] = field(default_factory=lambda: [None])
    committed_energy: list[npt.NDArray[np.float64] | None] = field(default_factory=lambda: [None])
    # Same-state GP energies handed directly from this commit to the
    # driver's total. One reader consumes the slot; commit and restore
    # invalidate it. This is not history and must never survive a rollback
    # or a later step.
    committed_points: list[tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64]] | None] = field(
        default_factory=lambda: [None]
    )
    failed: list[str | None] = field(default_factory=lambda: [None])
    # The bullet cells this trial PROVED folded -- exactly
    # (imppy/fem/fold_certificate.py) -- and stages for erosion when the
    # resolved projectile-fold rule Config.bullet_fold_erosion is on;
    # counted apart from selected-body geometric erosion.
    bullet_folds: list[npt.NDArray[np.bool_] | None] = field(default_factory=lambda: [None])
    erosion: dict[str, float] = field(
        default_factory=lambda: {
            "n_deleted_collapse": 0,
            "n_deleted_geometric": 0,
            "n_deleted_geometric_bullet": 0,
            "n_erosion_undecided_retained": 0,
            "n_bullet_fold_declared": 0,
            "n_bullet_fold_eroded": 0,
            # a -1 the EXACT fold certificate does not prove: declared
            # only, never removed
            "n_bullet_fold_unproved": 0,
            "n_bullet_certificate_unresolved": 0,
            # the collapse deletions that took a BULLET cell: the per-body
            # part of n_deleted_collapse, so the report can tell numerical
            # removal from a body without a failure model apart from the
            # plate's
            "n_deleted_collapse_bullet": 0,
            # the physical mass [kg] removed by cause, global (booked after
            # the reduction): the deleted cells' Physical removed mass
            # split by removal criterion; together they are
            # mass.removed_physical_mass, using NodalMass.cell_mass's
            # partition of unity
            "removed_mass_damage": 0.0,
            "removed_mass_collapse": 0.0,
            "removed_mass_geometric": 0.0,
        }
    )


@dataclass(frozen=True, slots=True)
class TransactionOutput:
    monitor: TextIO
    pending: list[list[tuple[str, str]] | None] = field(default_factory=lambda: [None])

    def report(self, msg: str) -> None:
        """Publish now, or stage the message until commit."""
        if self.pending[0] is None:
            print(msg)
        else:
            self.pending[0].append(("print", msg))

    def comment(self, line: str) -> None:
        """Write a monitor comment now, or stage it in a transaction."""
        if self.pending[0] is None:
            self.monitor.write(line)
            self.monitor.flush()
        else:
            self.pending[0].append(("monitor", line))


@dataclass(frozen=True, slots=True)
class CellTransactions:
    """Coordinate accepted material/activity changes and their accounting.

    Staged cell removals can require mass relumping, contact topology
    refresh, work closure and geometry rechecks. Computational commit
    failures restore the transaction image; staged output is published
    afterward, outside that rollback scope. The enclosing solver owns the
    preceding material trial and nodal advance. Numerical removal and
    material failure remain distinct criteria and energy-transfer channels.
    """

    material: ConstitutiveRuntime
    mass: NodalMass
    stability: StabilityRuntime
    contact: ContactRuntime
    measures: ElementMeasures
    velocity: ArrayVector | PhysicalVector
    state: TransactionState
    output: TransactionOutput
    test_fault: tuple[int, str] | None = None
    distortion: DistortionRuntime | None = None
    work: DeferredWork | None = None
    mechanics: NodalDynamics | None = None
    prepare_endpoint: Callable[..., EventKick] | None = None
    # Point stresses used by the internal force, supplied by the FEM owner.
    cauchy_stress: Callable[[npt.NDArray[np.int64]], npt.NDArray[np.float64]] | None = None

    def __post_init__(self) -> None:
        if self.work is not None and self.cauchy_stress is None:
            raise ValueError(
                "a work account requires the material stress owner for removed-cell work"
            )
        # Establish the hook's rank-uniform presence once. Direct MPI users
        # need the same guarantee as the driver's matching command line.
        comm = getattr(self.material, "comm", None)
        if ds.is_distributed(comm):
            hooks = comm.allgather(self.test_fault)
            ds.COMMUNICATION.mpi["allgather"] += 1
            if any(hook != hooks[0] for hook in hooks):
                raise ValueError("deletion test fault must be identical on every rank")

    def _fault(self, site: str, *, step: int) -> None:
        if self.test_fault is None:
            return
        with collective_phase(self.material.comm, "deletion " + site):
            if self.test_fault == (step, site) and (
                self.material.comm is None or self.material.comm.rank == 1
            ):
                raise RuntimeError(
                    "--test-fault: forced failure at " + site + " (transaction witness)"
                )

    def constitutive_verdict(
        self, max_dep: float, *, constraint_failed: bool, eqp_crossing: bool, step: int, time: float
    ) -> ConstitutiveVerdict:
        """Pack MAX evidence at the post-return, pre-damage boundary.

        Quiet field inspection cannot publish an error before the driver
        has applied constitutive/constraint failure priority. On a field
        failure the driver invokes its existing diagnostic before aborting.
        EQP history is observed only after the two earlier failure channels
        are accepted.
        """
        # Read the verdict_lanes definition after the material update.
        lanes = self.verdict_lanes(
            constraint_failed=constraint_failed, eqp_crossing=eqp_crossing, step=step, time=time
        )
        values = ds.reduce_max(
            self.material.comm, [float(max_dep)] + [float(bool(v)) for v in lanes]
        )
        return ConstitutiveVerdict(float(values[0]), *(bool(v) for v in values[1:]))

    def verdict_lanes(
        self, *, constraint_failed: bool, eqp_crossing: bool, step: int, time: float
    ) -> list[bool]:
        """Return constitutive_verdict's local evidence as flags.

        Local only -- no collective -- and read at the same boundary: after
        the local return, before damage.
        """
        return [
            self.material.trial.nonfinite[0] is not None,
            bool(constraint_failed),
            bool(eqp_crossing),
            self.check_finite_fields(step, time, report=False) is not None,
        ]

    def verdict_from_counts(self, counts: npt.NDArray[np.float64]) -> ConstitutiveVerdict:
        """Return the agreed verdict from the completion's counts.

        A non-finite plastic-work booking marks the trial state after the
        agreement, on every rank alike (it reads the agreed sum), and
        counts too. max_dep is not part of it: its one consumer, the
        next-increment control, receives it agreed by the commit agreement
        (None here).
        """
        nonfinite = counts[0] > 0 or self.material.trial.nonfinite[0] is not None
        return ConstitutiveVerdict(
            None, bool(nonfinite), bool(counts[1] > 0), bool(counts[2] > 0), bool(counts[3] > 0)
        )

    def check_finite_fields(self, step: int, time: float, *, report: bool = True) -> str | None:
        """Return the first nonfinite primary field name, or None.

        This local scan is disabled by limits.abort_on_nan=false. Optional
        stored strain tensors join the primary stress/history/nodal arrays.
        report controls detailed printing, not the scan or its result; the
        caller must agree the returned failure before the next MPI phase.
        """
        # The pre-update caller cannot reuse the preceding verdict
        # wholesale: damage commit writes history.damage AFTER that
        # verdict, and constraint and drift writers have since changed the
        # nodal state.
        if not self.material.cfg.limits.abort_on_nan:
            return None
        checks = [
            ("u_h", as_array(self.material.displacement.vec)),
            ("vel_half", as_array(self.velocity)),
            ("p_gp", as_array(self.material.history.p.vec)),
            ("eqp_gp", as_array(self.material.history.eqp.vec)),
            ("damage_gp", as_array(self.material.history.damage.vec)),
            ("s11_gp", as_array(self.material.history.s11.vec)),
            ("s22_gp", as_array(self.material.history.s22.vec)),
            ("s33_gp", as_array(self.material.history.s33.vec)),
            ("s12_gp", as_array(self.material.history.s12.vec)),
            ("s23_gp", as_array(self.material.history.s23.vec)),
            ("s13_gp", as_array(self.material.history.s13.vec)),
        ]
        if self.material.cfg.debug.store_strain_tensors:
            history = self.material.history
            for prefix, tensor in (("e", history.e), ("ep", history.ep)):
                if tensor is None:
                    raise TypeError(f"strain storage enabled but {prefix} history is missing")
                for index, component in enumerate(("11", "22", "33", "12", "23", "13")):
                    checks.append((f"{prefix}{component}_gp", as_array(tensor[index].vec)))
        scan = getattr(getattr(self.material, "kernels", None), "first_nonfinite", None)
        if not report and scan is not None:
            # one native scan of the same list, in its order: the first
            # array holding a non-finite value is the one _all_finite
            # rejects first (min/max propagate NaN, an infinity is an
            # extremum)
            index = scan([arr for _, arr in checks])[0]
            return None if index < 0 else checks[index][0]
        for name, arr in checks:
            if not _all_finite(arr):
                if not report:
                    return name
                _bad_idx = np.where(~np.isfinite(arr))[0]
                print(
                    f"Abort: non-finite values detected in {name} at step={step}, time={time:.6e}, "
                    f"count={len(_bad_idx)}, first_indices={_bad_idx[:10]}, "
                    f"sample_vals={arr[_bad_idx[:5]]}"
                )
                # If it's a GP field, check which material
                if "_gp" in name and len(self.material.gp.mat_idx) == len(arr):
                    _mat_bad = self.material.gp.mat_idx[_bad_idx[:10]]
                    print(f"  Material of bad GPs: {_mat_bad} (0=plate, 1=bullet)")
                return name
        return None

    def _relump(
        self,
        *,
        step: int,
        time: float,
        dt_step: float,
        mass_before: tuple[npt.NDArray[np.float64], ...] | None = None,
    ) -> None:
        """Rebuild row-sum lumped mass inverse with current cell_active.

        Also tracks the kinetic energy that leaves with the removed mass,
        into energy_transfers.removed_kinetic channel.

        Under `retain`, a deleted cell keeps its last numerical inertia.
        Under `freeze`, an orphan loses its full baseline numerical inertia
        and the corresponding kinetic energy is recorded. Physical removed
        mass and momentum are accounted separately under either
        numerical-mass policy.
        """
        # A transaction already owns independent pre-mutation copies.
        # Borrow those read-only for this one relump; standalone calls
        # still copy.
        with collective_phase(self.material.comm, "relump buffers"):
            if mass_before is None:
                mlump_old = self.mass.array.copy()
                physical_old = self.mass.physical.copy()
            else:
                mlump_old, physical_old = mass_before
            physical_new = np.empty_like(physical_old)
        # The one place that knows the per-element activity records what
        # the inertia is assembled against: the current value while the
        # element exists, frozen at its last nonzero value once it is
        # deleted.
        if getattr(self.mass, "inertia_cell", None) is not None:
            with collective_phase(self.material.comm, "inertia activity"):
                _act = np.asarray(self.material.cells.array, dtype=float)
                _inertia = self.mass.inertia_cell.vec.FV().NumPy()
                _live = _act > 0.0
                _inertia[_live] = _act[_live]
        diag_arr = self.mass.relumped(self.material.cells.cf, physical_out=physical_new)
        with collective_phase(self.material.comm, "relump kinetic preparation"):
            inverse_new = MassPolicy.inverse_values(diag_arr, self.mass.free)
            self.mass.array[:] = diag_arr
            self.mass.physical[:] = physical_new
            v_arr = as_array(self.velocity)
            v_sq = v_arr * v_arr
            d_mass = mlump_old - self.mass.array
            kinetic_local = (
                np.sum((d_mass * v_sq)[self.mass.owned])
                if self.material.comm is not None
                else np.sum(d_mass * v_sq)
            )
            if not np.isfinite(kinetic_local):
                raise FloatingPointError("non-finite local erosion kinetic energy")
        dE_kin = 0.5 * self.material.sum(kinetic_local)
        # The distributed nodal engine reads only the mirror's sign. The
        # relump has already assembled and published physical mass on every
        # local owner/ghost node; retained/floor numerical inertia is
        # separate. Other contact paths still consume the activity weight
        # projection.
        mirror_from_mass = getattr(self.contact, "engine", None) is not None
        with collective_phase(self.material.comm, "relump bookkeeping"):
            if np.isfinite(dE_kin) and dE_kin > 0:
                self.material.energy_transfers.removed_kinetic = _finite_accumulation(
                    self.material.energy_transfers.removed_kinetic,
                    float(dE_kin),
                    "removed kinetic energy",
                )
            elif not np.isfinite(dE_kin):
                raise FloatingPointError(f"non-finite erosion kinetic energy: {dE_kin!r}")
            self.mass.record_removed_mass_momentum(mlump_old, physical_old, v_arr)
            if self.material.cfg.limits.orphan_node_policy == "freeze":
                v_arr[physical_new == 0.0] = 0.0
            self.mass.inverse[:] = inverse_new
            if mirror_from_mass:
                self.material.cells.sync_h1(
                    mask=self.mass.physical[: self.material.n_vertices] > 0.0
                )
            self.stability.transitions.constraint_rows_dirty = True
        if self.material.cfg.limits.orphan_node_policy == "freeze":
            self.material.refresh_orphan_kinematics(self.velocity)
        if not mirror_from_mass:
            # These paths read the projected activity values, not just
            # support.
            self.material.cells.sync_h1(comm=self.material.comm)
        # The increment selected next must not reuse a bound this relump
        # invalidated: the composite element bound is re-evaluated here
        # from the cached SVD with the NEW inverse mass and activity
        # weights. Selection refreshes constraint rows against current
        # inverse mass; only a lagged pair timestep uses the cumulative
        # mass ratio. A rebuilt contact inventory supplies its own detached
        # rows.
        self.stability.recompute_element_bound(dt_step=dt_step, report=self.output.report)
        self._fault("relump", step=step)

    def _rebuild_surface(
        self,
        *,
        step: int,
        time: float,
        dt_step: float,
        topology_motion: ContactTopologyInterval | None = None,
        endpoint_step: int | None = None,
        endpoint_time: float | None = None,
        endpoint_kick: EventKick | None = None,
    ) -> None:
        endpoint_time = time + dt_step if endpoint_time is None else endpoint_time
        kick = (
            endpoint_kick if endpoint_kick is not None else getattr(topology_motion, "kick", None)
        )
        if kick is not None:
            # The event kick needs the same numerical-inertia authority
            # before publishing a new boundary or its zero-motion energy
            # transfer.
            with collective_phase(self.material.comm, "event numerical inertia"):
                active = self.mechanics.event_for(  # type: ignore[union-attr]
                    step=step + 1 if endpoint_step is None else endpoint_step,
                    time=endpoint_time,
                    dt_previous=dt_step,
                )
                if active is None or not active.authorizes(kick):
                    raise RuntimeError("event kick lost its whole-force authority")
        changed = self.contact.refresh_surface(
            step=step if endpoint_step is None else endpoint_step,
            time=endpoint_time,
            report=self.output.report,
        )
        removal_event = _event_timers.ACTIVE
        if removal_event is not None:
            removal_event.mark("refresh")
        if changed:
            self._fault("rebuild", step=step)
        if topology_motion is not None:
            # Centered events completed the old boundary. Geometric joints
            # carry left storage/work instead; both now evaluate the actual
            # exposed boundary and publish its detached next-step bound.
            self.stability.transitions.prepass = None
            bound = self.contact.finish_topology_motion(
                topology_motion,
                endpoint_step=endpoint_step,  # type: ignore[arg-type]
                endpoint_time=endpoint_time,
                completed_dt=dt_step,
                monitor=self.output.comment,
            )
            if removal_event is not None:
                removal_event.mark("finish")
            if bound is None:
                raise RuntimeError("topology completion did not provide a contact bound")
            self.stability.transitions.prepass = bound
        elif changed:
            # A later topology change replaces the earlier inventory, it
            # does not merge two bounds. The transaction snapshot retains
            # rollback.
            self.stability.transitions.prepass = None
            self._prepare_contact_state(
                step=step,
                time=time,
                dt_step=dt_step,
                endpoint_time=endpoint_time,
                endpoint_step=endpoint_step,
            )
            if removal_event is not None:
                removal_event.mark("prepass")

    def _prepare_contact_state(
        self,
        *,
        step: int,
        time: float,
        dt_step: float,
        endpoint_time: float | None = None,
        endpoint_step: int | None = None,
    ) -> None:
        self.contact.prepass(
            step=step,
            time=time,
            dt_step=dt_step,
            endpoint_time=endpoint_time,
            endpoint_step=endpoint_step,
            monitor=self.output.comment,
        )

    def collapse_deletion_set(self) -> npt.NDArray[np.bool_] | None:
        """Return the STAGED hard deletion of the step.

        With distortion.delete_collapsed_elements, an EXISTING
        selected-body element in which a point collapsed by the abort's own
        criterion (det F below limits.j_gp_abort or sigma_min below
        limits.sigma_gp_abort at the fresh SVD; inversion, det F <= 0, is
        the special case) is staged, and the collapse evidence over the
        survivors is recorded for the verdict that follows. NOTHING CHANGES
        HERE -- no cell, no energy_transfers, no activity, no mass, no
        surface: the raw existing-point minima keep the validity history,
        the survivors' minima decide the abort, the staged lanes sit out
        the trial in `material.trial.excluded`, and deletion is committed
        at the accepted-state boundary with damage failures by
        `commit_constitutive_step`. Returns the element mask, or None when
        nothing is staged: the policy off, no collapsed existing point, or
        the batched SVD unavailable (the per-point fallback fails closed to
        the abort).
        """
        self.state.survivors[0] = None
        if not self.material.cfg.distortion.delete_collapsed_elements:
            return None
        if self.material.agreed(
            self.stability.points.svd.S[0] is None or self.material.kinematics.J[0] is None
        ):
            return None
        # Share local preparation failures with the existing global
        # decision; a bad index/shape must not unwind while peers enter
        # survivor sums.
        with collective_phase(
            self.material.comm, "collapse point selection", max_count=1
        ) as decision:
            exist = self.material.gp.active_mask(self.material.cfg, self.material.cells)
            _stretch, _J = _collapse_metrics(self.stability, self.material)
            pts = (
                self.material.kernels.collapsed_points(
                    _stretch,
                    _J,
                    j_abort=self.material.cfg.limits.j_gp_abort,
                    sigma_abort=self.material.cfg.limits.sigma_gp_abort,
                )
                & exist
            )
            selection = getattr(self.material.cfg.distortion, "collapse_deletion_bodies", "both")
            if selection != "both":
                pts &= body_mask(self.material.gp.mat_idx, selection)
            decision[0] = bool(np.any(pts))
        if not decision[0]:
            return None
        with collective_phase(self.material.comm, "collapse survivor preparation"):
            if self.state.point_to_element[0] is None:
                self.state.point_to_element[0] = np.repeat(
                    np.arange(len(self.material.gp.counts)), self.material.gp.counts
                )
            el: npt.NDArray[np.bool_] = self.material.kernels.elements_with_points(
                pts, self.state.point_to_element[0], len(self.material.gp.counts)
            )
            # Unselected collapsed points retain their ordinary abort
            # authority.
            surv = exist & ~np.repeat(el, self.material.gp.counts)
            local_minima = self.material.kernels.collapse_evidence(_stretch, _J, surv)
            self.state.survivors[0] = local_minima
        if self.material.comm is not None:
            # An empty worker contributes +inf, not the raw (possibly
            # collapsed) global minimum. If NO survivor exists globally,
            # keep the abort.
            self.state.survivors[0] = _reduce_survivor_minima(self.material, surv, local_minima)
        return el

    def stage_collapse_trial(self) -> np.ndarray | None:
        """Stage element deletion and its GP trial exclusions.

        Collective under MPI: even an empty rank receives a (possibly
        empty) mask when a worker stages collapse. Preserve the shared
        storage cells; every new trial clears old masks when no collapse is
        staged.
        """
        elements = self.collapse_deletion_set()
        if self.material.cfg.distortion.enable_geometric_erosion:
            geometric = self.state.geometric[0]
            if self.material.agreed(geometric is not None):
                if elements is None:
                    elements = np.zeros(len(self.material.gp.counts), dtype=bool)
                if geometric is not None:
                    elements |= geometric
                self._update_survivor_minima(elements)
        self.state.staged[0] = elements
        self.state.staged_work[0] = None
        if (
            self.work is not None
            and elements is not None
            and np.any(elements & (self.material.cells.array > 0.0))
        ):
            geometric = self.state.geometric[0]
            m_geo = elements & geometric if geometric is not None else np.zeros_like(elements)
            u = as_array(self.material.displacement.vec)
            self.state.staged_work[0] = self._interval_work(
                u - as_array(self.work.displacement_increment), (elements & ~m_geo, m_geo)
            )
        self.material.trial.excluded[0] = (
            np.repeat(elements, self.material.gp.counts) if elements is not None else None
        )
        return elements

    def _interval_work(
        self,
        displacement: npt.NDArray[np.float64],
        masks: Sequence[npt.NDArray[np.bool_]],
    ) -> npt.NDArray[np.float64]:
        """Return the rank-local 1/2 f(u).du of each masked cell set.

        One deletion-time operator with one kinematic evaluation per set,
        on the masked cells' own geometry and points; the rank sums enter
        the existing removal reductions.
        """
        geometry, activity = self.material.geometry, self.material.cells.array
        group = (
            self.material.hg_material[0].material_group()
            if _hg_state_references(self.material) is not None
            else None
        )
        increment, work = as_array(self.work.displacement_increment), np.zeros(len(masks))  # type: ignore[union-attr]
        for k, m in enumerate(masks):
            cells = np.flatnonzero(m & (activity > 0.0))
            if cells.size:
                counts = geometry.gp_counts[cells]
                offsets = np.concatenate(([0], np.cumsum(counts)))
                point_indices = np.repeat(
                    geometry.gp_offsets[cells] - offsets[:-1], counts
                ) + np.arange(offsets[-1])
                part = dataclasses.replace(
                    geometry,
                    elverts=geometry.elverts[cells],
                    nvert=geometry.nvert[cells],
                    gp_counts=counts,
                    gp_offsets=offsets,
                    gp2el=np.repeat(np.arange(cells.size), counts),
                    gradN=geometry.gradN[point_indices],
                    weights=geometry.weights[point_indices],
                )
                F = np.eye(3)[None] + gp_gradients(
                    displacement, geometry.n_vertices, part.elverts, part.gp2el, part.gradN
                )
                C = cofactor3(F)
                force = internal_force(
                    part,
                    displacement,
                    self.cauchy_stress(point_indices),  # type: ignore[misc]
                    activity=activity[cells],
                    prepared_cofactor=C,
                )
                if group is not None and np.any(m[group["cells"]]):
                    record = SimpleNamespace(F=F, cofactor=C, determinant=det3_closed(F))
                    force = force + self.material.hg_material[0].material_force(
                        displacement,
                        np.where(m & (activity > 0.0), activity, 0.0),
                        record,
                        as_array(self.material.history.p.vec),
                        record_points=point_indices,
                    )
                work[k] = 0.5 * float(np.dot(force, increment))
        return work

    def take_committed_points(self) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64]] | None:
        """Consume this commit's points for the driver energy total."""
        pair, self.state.committed_points[0] = self.state.committed_points[0], None
        return pair

    def _projectile_fold_trial(
        self,
        guard: CellAdmissibility,
        displacement: npt.NDArray[np.float64],
        bodies: npt.NDArray[np.int32],
        eligible: npt.NDArray[np.bool_],
    ) -> tuple[None, dict[str, Any]] | tuple[npt.NDArray[np.bool_], None]:
        """Check unselected cells, then classify exact folds."""
        mat = self.material
        failures = guard.inspect_all(displacement, np.where(eligible, 0.0, mat.cells.array))
        # Unselected target cells require ordinary validity. Only the
        # applicable projectile-fold rule can retain unproved/unresolved
        # projectile cells; body-specific DC combinations keep their
        # ordinary validity requirement.
        for failure_record in failures:
            if (
                "error" in failure_record
                or failure_record.get("min_sample") is None
                or bodies[failure_record["local_element"]] == 0
                or not mat.cfg.projectile_fold_rule_applicable
            ):
                return None, failure_record
        folds = np.zeros(len(mat.gp.counts), dtype=bool)
        if failures:
            # Declarations precede proofs; unresolved/unproved retained
            # cells remain findings even when no removal mask is published.
            self.state.erosion["n_bullet_fold_declared"] += len(failures)
            self.state.erosion["n_bullet_certificate_unresolved"] += sum(
                failure_record.get("outcome") != "below_threshold" for failure_record in failures
            )
            if mat.cfg.bullet_fold_erosion:  # the resolved rule (null = auto)
                for failure_record in failures:
                    if (
                        failure_record.get("outcome") == "below_threshold"
                        and failure_record.get("verdict") == -1
                    ):
                        if (
                            eligible[failure_record["local_element"]]
                            or bodies[failure_record["local_element"]] == 0
                        ):
                            raise ValueError(
                                "automatic projectile fold erosion attempted outside an "
                                "unselected bullet"
                            )
                        # Irreversible removal requires det J * sign(ref)
                        # <= 0 in exact arithmetic at an in-domain witness
                        # of this trial. A nominal -1 alone is only a
                        # declaration.
                        proven, _ = (
                            proven_fold(
                                failure_record.get("reference"),  # type: ignore[arg-type]
                                failure_record.get("trial_coordinates"),  # type: ignore[arg-type]
                                min_ratio=failure_record.get("min_ratio", 0.0),
                                max_depth=failure_record.get("max_depth", 6),
                            )
                            if failure_record.get("reference") is not None
                            else (False, None)
                        )
                        if proven:
                            folds[failure_record["local_element"]] = True
                        else:
                            self.state.erosion["n_bullet_fold_unproved"] += 1
        return folds, None

    def _geometric_erosion_trial(
        self,
        guard: CellAdmissibility,
        displacement: npt.NDArray[np.float64],
        eligible: npt.NDArray[np.bool_],
    ) -> tuple[None, dict[str, Any]] | tuple[npt.NDArray[np.bool_], None]:
        """Prove threshold violations; check ambiguous retained cells."""
        mat = self.material
        failures = guard.inspect_all(
            displacement,
            np.where(eligible, mat.cells.array, 0.0),
            min_ratio=mat.cfg.distortion.geometric_erosion_j_min,
        )
        mask = np.zeros(len(mat.gp.counts), dtype=bool)
        uncertain: list[int] = []
        for failure_record in failures:
            if (
                failure_record.get("outcome") == "unresolved"
                and failure_record.get("verdict") == 0
                and failure_record.get("min_sample") is not None
                and "error" not in failure_record
            ):
                uncertain.append(failure_record["local_element"])
                continue
            if (
                failure_record.get("outcome") != "below_threshold"
                or failure_record.get("verdict") != -1
            ):
                return None, failure_record
            e = failure_record["local_element"]
            if not eligible[e]:
                raise ValueError("geometric erosion attempted on an ineligible element")
            # A rounded negative margin cannot authorize removal. Without
            # an exact in-domain threshold witness, the mandatory guard
            # must certify the retained cell.
            if proven_threshold(
                failure_record.get("reference"),  # type: ignore[arg-type]
                failure_record.get("trial_coordinates"),  # type: ignore[arg-type]
                min_ratio=mat.cfg.distortion.geometric_erosion_j_min,
                max_depth=failure_record.get("max_depth", 6),
            ):
                mask[e] = True
            else:
                uncertain.append(e)
        if uncertain:
            retained = np.zeros_like(mat.cells.array)
            retained[uncertain] = mat.cells.array[uncertain]
            failure = guard.inspect(displacement, retained)
            if failure is not None:
                return None, failure
            # Local evaluation events, not unique cells/deletions. Only
            # this counter is summed at terminal reporting; others are
            # global.
            self.state.erosion["n_erosion_undecided_retained"] += len(uncertain)
        return mask, None

    def _stage_geometric_masks(
        self,
        guard: CellAdmissibility,
        displacement: npt.NDArray[np.float64],
        folds: npt.NDArray[np.bool_],
        mask: npt.NDArray[np.bool_],
    ) -> dict[str, Any] | None:
        """Publish proved trial masks, then classify old-map work."""
        mat = self.material
        if np.any(folds):
            self.state.bullet_folds[0] = folds
            mask |= folds
        if np.any(mask):
            self.state.geometric[0] = self.state.staged[0] = mask
            mat.trial.excluded[0] = np.repeat(mask, mat.gp.counts)
            # Preserve centered events when staged cells' old maps remain
            # positive; a nonpositive/unproved map cannot supply an old
            # right force.
            old_maps = guard.inspect_all(
                displacement, np.where(mask, mat.cells.array, 0.0), min_ratio=0.0
            )
            for failure_record in old_maps:
                if (
                    "error" in failure_record
                    or failure_record.get("min_sample") is None
                    or not np.isfinite(failure_record["min_sample"])
                ):
                    return failure_record
            self.state.geometric_joint[0] = bool(old_maps)
        return None

    def stage_cell_trial(self, guard: CellAdmissibility) -> dict[str, Any] | None:
        """Classify the trial locally.

        The driver agrees failures before use.

        Selected-body removal requires a proved threshold violation. The
        applicable automatic projectile-fold rule can additionally stage
        exact folds on the unselected projectile; unresolved or unproved
        projectile violations are declared and retained under that rule.
        Other retained cells require the ordinary numerical-validity proof;
        nonfinite or unclassifiable geometry stops the trial. Damage alone
        enables no geometric-removal policy. No accepted cell, history,
        force or mass is changed here.
        """
        self.state.geometric[0] = self.state.staged[0] = self.state.bullet_folds[0] = None
        self.state.staged_work[0] = None
        self.state.geometric_joint[0] = False
        self.material.trial.excluded[0] = None
        mat = self.material
        displacement = as_array(mat.displacement.vec)
        if not mat.cfg.distortion.enable_geometric_erosion:
            return guard.inspect(displacement, mat.cells.array)
        try:
            bodies = mat.gp.mat_idx[mat.gp.offsets[:-1].astype(int)]
            eligible = body_mask(
                bodies, getattr(mat.cfg.distortion, "geometric_erosion_bodies", "plate")
            )
            folds, failure = self._projectile_fold_trial(guard, displacement, bodies, eligible)
            if failure is not None:
                return failure
            mask, failure = self._geometric_erosion_trial(guard, displacement, eligible)
            if failure is not None:
                return failure
            return self._stage_geometric_masks(guard, displacement, folds, mask)  # type: ignore[arg-type]
        except Exception as exc:
            return dict(
                rank=mat.comm.rank if mat.comm is not None else 0,
                error=f"geometric erosion classification failed: {exc}",
            )

    def _update_survivor_minima(self, elements: npt.NDArray[np.bool_]) -> None:
        mat, points = self.material, self.stability.points
        missing = points.svd.S[0] is None or mat.kinematics.J[0] is None
        if mat.agreed(missing):
            raise RuntimeError("staged geometric erosion requires fresh survivor metrics")
        with collective_phase(mat.comm, "geometric survivor preparation"):
            survivors = mat.gp.active_mask(mat.cfg, mat.cells) & ~np.repeat(elements, mat.gp.counts)
            collapse_minima = mat.kernels.collapse_evidence(
                *_collapse_metrics(self.stability, mat), survivors
            )
        self.state.survivors[0] = _reduce_survivor_minima(mat, survivors, collapse_minima)

    def collapse_check_minima(self) -> tuple[float, ...]:
        """Return the stretch/J minima used by the collapse check.

        The validity history reads the raw cells directly and never these
        (a collapsed point is a validity crossing whether or not it is
        deleted).
        """
        collapse_minima = self.state.survivors[0]
        if collapse_minima is None:
            return self.stability.points.sigma_min[0], self.stability.points.J_min[0]
        smin, jmin = collapse_minima
        return (self.stability.points.sigma_min[0] if smin is None else smin), (
            self.stability.points.J_min[0] if jmin is None else jmin
        )

    def snapshot(self, *, full: bool = True) -> dict[str, Any]:
        """Capture the post-trial material beforeimage before commit.

        The partial image covers energy, thermal/damage state and staged
        work. A full image additionally owns activity, mass, contact,
        velocity and stability rollback data. This does not undo the
        preceding material trial; the enclosing solver owns that larger
        rollback scope.
        """
        snap = CellTransactions._material_snapshot(self)
        if not full:
            return snap
        return CellTransactions._extend_deletion_snapshot(self, snap)

    def _material_snapshot(self) -> dict[str, Any]:
        """Capture the material image for partial and full rollback."""
        snap = {
            "energy_transfers": {
                f.name: getattr(self.material.energy_transfers, f.name)
                for f in dataclasses.fields(self.material.energy_transfers)
            },
            "step_book": dict(self.material.trial.book),
            "dmg_trial": self.material.trial.damage[0],
            "thermal": (
                self.material.thermal.snapshot() if self.material.thermal is not None else None
            ),
            "thermal_fields": (
                (
                    as_array(self.material.history.p.vec).copy(),
                    self.material.memory.w_ref[0],
                    self.material.memory.u_plus[0],
                    self.material.memory.u_minus[0],
                    self.material.memory.stats["n_pfloor"],
                )
                if self.material.cfg.thermal.dilatation
                else None
            ),
            "damage": (
                (
                    as_array(self.material.history.damage_init.vec).copy(),
                    as_array(self.material.history.damage.vec).copy(),
                    as_array(self.material.degradation.vec).copy(),  # type: ignore[union-attr]
                )
                if self.material.cfg.limits.enable_damage
                else None
            ),
            "dmg_stats": dict(self.material.trial.damage_stats),
            "ero_stats": dict(self.state.erosion),
            "staged": (
                self.state.staged[0],
                self.material.trial.excluded[0],
                self.state.survivors[0],
                self.state.geometric[0],
                self.state.geometric_joint[0],
                self.state.staged_work[0],
            ),
            # The energy snapshot is replaced, never modified in-place.
            "se_committed": self.state.committed_energy[0],
            # the hexahedra's 8-point state: commit swaps whole objects, so
            # the references suffice; and the committed total of its named
            # channel
            "hourglass_state": _hg_state_references(self.material),
            "material_hg_work_corr": (
                list(self.material.material_hg_work_corr)
                if hasattr(self.material, "material_hg_work_corr")
                else None
            ),
        }
        if hasattr(self.material, "point_work"):
            # Commit rebinds this accepted-work map; its old array is never
            # changed in place, so retaining the reference also restores
            # None.
            snap["point_work"] = self.material.point_work[0]
        return snap

    def _extend_deletion_snapshot(self, snap: dict[str, Any]) -> dict[str, Any]:
        """Extend the material image with coupled removal owners."""
        record: ContactRecord | None = getattr(self.contact, "record", None)
        work: DeferredWork | None = getattr(self, "work", None)
        snap.update(
            {
                "contact_accounting": copy.deepcopy(self.contact.accounting),
                # The per-birth sink appends deletion and surface-lifecycle
                # rows inside this transaction. Other rows and its
                # accumulators belong to the preceding live evaluation,
                # booked outside this commit. Keep their accepted history
                # and truncate only these append-only event lists on
                # rollback; no sink file is written inside the transaction.
                "contact_record_rows": (
                    None
                    if record is None
                    else {kind: len(record.rows[kind]) for kind in ("deletion", "lifecycle")}
                ),
                "activity": self.material.cells.array.copy(),
                "h1": (
                    np.asarray(as_array(self.material.cells.h1.vec)).copy()
                    if self.material.cells.h1 is not None
                    else None
                ),
                "mass": MassPolicy.snapshot(self.mass),
                "velocity": as_array(self.velocity).copy(),
                "preparation": KinematicPreparation.snapshot(self.material.kinematics.preparation),
                # Under the MPI engine the runtime's startup topology is
                # never written (every writer of a topology's cells is a
                # serial path): held by reference; the serial runtime keeps
                # its deep copy
                "cstate": copy.deepcopy(self.contact.state),
                "ctopo": (
                    self.contact.topo
                    if getattr(self.contact, "engine", None) is not None
                    else copy.deepcopy(self.contact.topo)
                ),
                # The engine's transaction form: its replace-only objects
                # by reference (solver.py
                # DistributedContact.transaction_snapshot); a fixture
                # engine without it keeps snapshot(), with the same failure
                # checks
                "distributed_contact": (
                    getattr(
                        self.contact.engine, "transaction_snapshot", self.contact.engine.snapshot
                    )()
                    if self.contact.engine is not None
                    else None
                ),
                "evidence": (self.stability.points.sigma_min[0], self.stability.points.J_min[0]),
                "dt": (
                    self.stability.dt.lambda_elem[0],
                    self.stability.dt.s5_elem[0],
                    self.stability.dt.reference_wave[0],
                ),
                "prepass": self.stability.transitions.prepass,
                # the deletion hand-off: a rolled-back deletion never
                # happened (the tuple is immutable: no copy)
                "deletion_note": getattr(self.contact, "deletion_note", None),
                "constraint_rows_dirty": self.stability.transitions.constraint_rows_dirty,
                "element_bound_step": self.stability.transitions.element_bound_step,
                "corner_force_removal": (
                    (work.corner_force_removal_work, work.corner_force_removed_potential)
                    if work is not None
                    else None
                ),
            }
        )
        topology_snapshot = getattr(self.contact, "topology_snapshot", None)
        if topology_snapshot is not None:
            snap["contact_topology_motion"] = topology_snapshot()
        mechanics: NodalDynamics | None = getattr(self, "mechanics", None)
        if mechanics is not None:
            snap["event_kick"] = mechanics.event
        if work is not None and hasattr(work, "endpoint_pending"):
            force = work.endpoint_force
            snap["event_work"] = (
                force,
                None if force is None else as_array(force).copy(),
                work.endpoint_pending,
                work.endpoint_bulk,
            )
        return snap

    def restore(self, snap: dict[str, Any]) -> None:
        """Restore the snapshot without replacing shared owner handles."""
        CellTransactions._restore_material_snapshot(self, snap)
        if "activity" in snap:
            CellTransactions._restore_deletion_snapshot(self, snap)

    def _restore_material_snapshot(self, snap: dict[str, Any]) -> None:
        """Restore material history and staged work."""
        self.state.committed_points[0] = None
        for k, v in snap["energy_transfers"].items():
            setattr(self.material.energy_transfers, k, v)
        self.material.trial.book.clear()
        self.material.trial.book.update(snap["step_book"])
        self.material.trial.damage[0] = snap["dmg_trial"]
        if "point_work" in snap:
            self.material.point_work[0] = snap["point_work"]
        if snap["thermal"] is not None:
            self.material.thermal.restore(snap["thermal"])  # type: ignore[union-attr]
        if snap["thermal_fields"] is not None:
            p, wr, up, um, floors = snap["thermal_fields"]
            as_array(self.material.history.p.vec)[:] = p
            (
                self.material.memory.w_ref[0],
                self.material.memory.u_plus[0],
                self.material.memory.u_minus[0],
            ) = wr, up, um
            self.material.memory.stats["n_pfloor"] = floors
        if snap["damage"] is not None:
            as_array(self.material.history.damage_init.vec)[:] = snap["damage"][0]
            as_array(self.material.history.damage.vec)[:] = snap["damage"][1]
            as_array(self.material.degradation.vec)[:] = snap["damage"][2]  # type: ignore[union-attr]
        self.material.trial.damage_stats.clear()
        self.material.trial.damage_stats.update(snap["dmg_stats"])
        self.state.erosion.clear()
        self.state.erosion.update(snap["ero_stats"])
        (
            self.state.staged[0],
            self.material.trial.excluded[0],
            self.state.survivors[0],
            self.state.geometric[0],
            self.state.geometric_joint[0],
            self.state.staged_work[0],
        ) = snap["staged"]
        self.state.committed_energy[0] = snap["se_committed"]
        _restore_hg_state(snap.get("hourglass_state"))
        if snap.get("material_hg_work_corr") is not None:
            self.material.material_hg_work_corr[:] = snap["material_hg_work_corr"]

    def _restore_deletion_snapshot(self, snap: dict[str, Any]) -> None:
        """Restore the coupled removal image after the material stage."""
        restore_record(self.contact.accounting, snap["contact_accounting"])
        if snap.get("contact_record_rows") is not None:
            for kind, length in snap["contact_record_rows"].items():
                del self.contact.record.rows[kind][length:]  # type: ignore[union-attr]
        self.material.cells.array[:] = snap["activity"]
        if snap["h1"] is not None:
            as_array(self.material.cells.h1.vec)[:] = snap["h1"]  # type: ignore[union-attr]
        MassPolicy.restore(self.mass, snap["mass"])
        as_array(self.velocity)[:] = snap["velocity"]
        KinematicPreparation.restore(self.material.kinematics.preparation, snap["preparation"])
        restore_record(self.contact.state, snap["cstate"])
        if (
            snap["ctopo"] is not self.contact.topo
        ):  # Held by reference under MPI: nothing to write back
            restore_record(self.contact.topo, snap["ctopo"])
        if self.contact.engine is not None:
            self.contact.engine.restore(snap["distributed_contact"])
        self.stability.points.sigma_min[0], self.stability.points.J_min[0] = snap["evidence"]
        (
            self.stability.dt.lambda_elem[0],
            self.stability.dt.s5_elem[0],
            self.stability.dt.reference_wave[0],
        ) = snap["dt"]
        self.stability.transitions.prepass = snap["prepass"]
        if hasattr(self.contact, "deletion_note"):
            self.contact.deletion_note = snap.get(
                "deletion_note"
            )  # cleared with the deletion it noted
        self.stability.transitions.constraint_rows_dirty = snap["constraint_rows_dirty"]
        self.stability.transitions.element_bound_step = snap["element_bound_step"]
        if snap["corner_force_removal"] is not None:
            self.work.corner_force_removal_work, self.work.corner_force_removed_potential = snap[  # type: ignore[union-attr]
                "corner_force_removal"
            ]
        if "contact_topology_motion" in snap:
            self.contact.restore_topology_snapshot(snap["contact_topology_motion"])
        if "event_kick" in snap:
            self.mechanics.event = snap["event_kick"]  # type: ignore[union-attr]
        if "event_work" in snap:
            force, values, self.work.endpoint_pending, self.work.endpoint_bulk = snap["event_work"]  # type: ignore[union-attr]
            self.work.endpoint_force = force  # type: ignore[union-attr]
            if force is not None:
                as_array(force)[:] = values

    def _stage_corner_force_removal(self, activity_before: npt.NDArray[np.float64]) -> None:
        if self.material.cfg.distortion.corner_force:
            with collective_phase(self.material.comm, "CORNER_FORCE removal owners"):
                if self.distortion is None or self.work is None:
                    raise RuntimeError(
                        "CORNER_FORCE cell removal requires distortion and deferred-work owners"
                    )
            self.work.stage_corner_force_removal(*self.distortion.removal_endpoint(activity_before))

    def _compute_removed_energy(
        self,
        staged: npt.NDArray[np.bool_],
        shares: npt.NDArray[np.float64],
        mask: npt.NDArray[np.bool_],
        elem_weight: npt.ArrayLike,
    ) -> float:
        """Compute removed energy of damaged and staged cells."""
        weights = np.asarray(elem_weight, dtype=float)
        damaged = mask & ~staged
        staged_cells = mask & staged
        energy = 0.0
        if np.any(damaged):
            damage_energy = self.material.energy_for_elements(
                damaged, elem_weight=np.where(damaged, weights, 0.0)
            )
            energy += damage_energy
            shares[0] += damage_energy
        if np.any(staged_cells):
            snapshot = self.state.committed_energy[0]
            if snapshot is None:
                raise RuntimeError("collapse deletion without a committed energy snapshot")
            energy += float(np.sum(np.where(staged_cells, weights, 0.0) * snapshot))
            geometric = self.state.geometric[0]
            geometric_cells = (
                staged_cells & geometric if geometric is not None else np.zeros_like(staged_cells)
            )
            # Keep the total's own sum; these are its criterion shares.
            shares[1] += float(
                np.sum(np.where(staged_cells & ~geometric_cells, weights, 0.0) * snapshot)
            )
            shares[2] += float(np.sum(np.where(geometric_cells, weights, 0.0) * snapshot))
        return energy

    def _removed_interval_work(
        self,
        deleted: npt.NDArray[np.bool_],
        staged: npt.NDArray[np.bool_],
        staged_work: npt.NDArray[np.float64] | None,
        dt_step: float,
    ) -> npt.NDArray[np.float64]:
        """Return damage/collapse/geometric shares of last-interval work.

        Staged cells add their saved left half and, when endpoint_pending
        selects an old-boundary right force, its right half. damage_dissip
        failures subtract the right half otherwise. _interval_work supplies
        half the full internal-force work, excluding the separate bulk
        viscosity.
        """
        work = np.zeros(3)
        if self.work is not None and dt_step > 0.0 and np.any(deleted):
            old_right = bool(self.work.endpoint_pending)
            geometric = self.state.geometric[0]
            staged_cells = deleted & staged
            geometric_cells = (
                staged_cells & geometric if geometric is not None else np.zeros_like(staged_cells)
            )
            displacement = as_array(self.material.displacement.vec)
            if np.any(staged_cells):
                if staged_work is None:
                    raise RuntimeError("staged cell removal without its left-endpoint work")
                work[1:] = staged_work
                if old_right:
                    work[1:] += self._interval_work(
                        displacement, (staged_cells & ~geometric_cells, geometric_cells)
                    )
            if not old_right and np.any(deleted & ~staged):
                work[0] = -self._interval_work(displacement, (deleted & ~staged,))[0]
        return work

    def _removed_cell_counts(
        self,
        deleted: npt.NDArray[np.bool_],
        staged: npt.NDArray[np.bool_],
        material_failures: npt.NDArray[np.int64] | None,
    ) -> tuple[int, ...]:
        """Return the local count packet, folds separate from erosion."""
        geometric = self.state.geometric[0]
        folds = self.state.bullet_folds[0]
        n_geo = int(np.count_nonzero(deleted & geometric)) if geometric is not None else 0
        n_fold = int(np.count_nonzero(deleted & folds)) if folds is not None else 0
        n_col = int(np.count_nonzero(deleted & staged)) - n_geo
        n_geo -= n_fold
        gp = self.material.gp
        n_col_bullet = 0
        n_geo_bullet = 0
        if getattr(gp, "mat_idx", None) is not None and getattr(gp, "offsets", None) is not None:
            bullet = gp.mat_idx[gp.offsets[:-1].astype(int)] != 0
            collapse_only = deleted & staged
            if geometric is not None:
                collapse_only = collapse_only & ~geometric
                threshold_only = deleted & geometric
                if folds is not None:
                    threshold_only = threshold_only & ~folds
                n_geo_bullet = int(np.count_nonzero(threshold_only & bullet))
            n_col_bullet = int(np.count_nonzero(collapse_only & bullet))
        material_hg_damage_deleted_cell_count = 0
        if material_failures is not None and len(material_failures):
            material_cells = np.zeros(len(deleted), dtype=bool)
            material_cells[np.asarray(material_failures, dtype=np.int64)] = True
            material_hg_damage_deleted_cell_count = int(
                np.count_nonzero(deleted & material_cells & ~staged)
            )
        return (
            n_col,
            n_geo,
            n_fold,
            n_col_bullet,
            material_hg_damage_deleted_cell_count,
            n_geo_bullet,
        )

    def _accumulate_removal_shares(self, e_before: float, shares: npt.NDArray[np.float64]) -> None:
        """Reduce removed energy, then accumulate energy/mass shares."""
        self.material.energy_transfers.removed_internal = _finite_accumulation(
            e_before,
            self.material.sum(self.material.energy_transfers.removed_internal - e_before),
            "removed internal energy",
        )
        # The total and its criterion shares have separate SUMs.
        global_shares = (
            ds.reduce_sum(self.material.comm, shares) if self.material.comm is not None else shares
        )
        energy_transfers = self.material.energy_transfers
        energy_transfers.removed_damage = _finite_accumulation(
            energy_transfers.removed_damage, float(global_shares[0]), "damage removal energy"
        )
        energy_transfers.removed_collapse = _finite_accumulation(
            energy_transfers.removed_collapse, float(global_shares[1]), "collapse removal energy"
        )
        energy_transfers.removed_geometric = _finite_accumulation(
            energy_transfers.removed_geometric, float(global_shares[2]), "geometric removal energy"
        )
        erosion = self.state.erosion
        erosion["removed_mass_damage"] = _finite_accumulation(
            erosion["removed_mass_damage"], float(global_shares[3]), "damage removal mass"
        )
        erosion["removed_mass_collapse"] = _finite_accumulation(
            erosion["removed_mass_collapse"], float(global_shares[4]), "collapse removal mass"
        )
        erosion["removed_mass_geometric"] = _finite_accumulation(
            erosion["removed_mass_geometric"], float(global_shares[5]), "geometric removal mass"
        )

    def _record_deletion_counts(
        self,
        deleted_now: npt.NDArray[np.bool_],
        staged_m: npt.NDArray[np.bool_],
        hg_failed_cells: npt.NDArray[np.int64] | None,
        n_del: int,
        e_before: float,
        *,
        step: int,
        endpoint_time: float,
        removal_event: EventTimers | None,
    ) -> tuple[int, ...]:
        """Record local deletions, aggregate counts, report the total."""
        with collective_phase(self.material.comm, "deletion counts"):
            # Every hard deletion is handed to contact before relumping and
            # rebuilding.
            if hasattr(getattr(self, "contact", None), "note_deletion"):
                self.contact.note_deletion(step, np.flatnonzero(deleted_now))
            self._record_deletions(deleted_now, staged_m, step=step, time=endpoint_time)
            (
                n_col,
                n_geo,
                n_fold,
                n_col_bullet,
                material_hg_damage_deleted_cell_count,
                n_geo_bullet,
            ) = CellTransactions._removed_cell_counts(self, deleted_now, staged_m, hg_failed_cells)
        if removal_event is not None:
            removal_event.cause("local_deleted", n_del)  # this rank's cells, before the SUM
        totals = ds.reduce_sum(
            self.material.comm,
            [
                n_del,
                n_col,
                n_geo,
                n_fold,
                n_col_bullet,
                material_hg_damage_deleted_cell_count,
                n_geo_bullet,
            ],
        )
        (
            n_del,
            n_col,
            n_geo,
            n_fold,
            n_col_bullet,
            material_hg_damage_deleted_cell_count,
            n_geo_bullet,
        ) = map(int, totals[:7])
        if removal_event is not None:
            removal_event.cause("n_deleted", n_del)
            removal_event.cause("n_collapsed", n_col)
            removal_event.cause("n_geometric", n_geo)
            removal_event.cause("n_fold", n_fold)
            removal_event.cause("n_collapsed_bullet", n_col_bullet)
            removal_event.cause(
                "material_hg_damage_deleted_cell_count", material_hg_damage_deleted_cell_count
            )
        with collective_phase(self.material.comm, "deletion record preparation"):
            if self.material.comm is not None:
                self.output.report(
                    f"[Deletion] Deleted {n_del} element(s) across the workers "
                    "(removed energy "
                    f"{self.material.energy_transfers.removed_internal - e_before:.3e} "
                    "J)."
                )
        return (
            n_del,
            n_col,
            n_geo,
            n_fold,
            n_col_bullet,
            material_hg_damage_deleted_cell_count,
            n_geo_bullet,
        )

    def _publish_deletion_counters(
        self, counts: tuple[int, ...], *, step: int, endpoint_time: float
    ) -> None:
        """Publish counters and survivor bounds after rebuilding."""
        (
            n_del,
            n_col,
            n_geo,
            n_fold,
            n_col_bullet,
            material_hg_damage_deleted_cell_count,
            n_geo_bullet,
        ) = counts
        with collective_phase(self.material.comm, "deletion counters"):
            self.material.trial.damage_stats["n_deleted"] += n_del - n_col - n_geo - n_fold
            self.state.erosion["n_deleted_collapse"] += n_col
            self.state.erosion["n_deleted_geometric"] += n_geo
            self.state.erosion["n_deleted_geometric_bullet"] += n_geo_bullet
            self.state.erosion["n_bullet_fold_eroded"] += n_fold
            self.state.erosion["n_deleted_collapse_bullet"] += n_col_bullet
            if (
                getattr(
                    getattr(self.material.cfg, "regularization", None), "hourglass_control", None
                )
                == "material"
            ):
                _stats = self.material.trial.damage_stats
                _stats["cum_material_hg_damage_deleted_cell_count"] = (
                    _stats.get("cum_material_hg_damage_deleted_cell_count", 0)
                    + material_hg_damage_deleted_cell_count
                )
            if n_col or n_geo or n_fold:
                smin, jmin = self.collapse_check_minima()
                kind = "GEOMETRIC_EROSION" if (n_geo or n_fold) else "COLLAPSE_DELETION"
                # The bullet_fold field is present only when a fold was
                # eroded.
                fold_note = f"bullet_fold={n_fold} " if n_fold else ""
                self.output.comment(
                    f"# {kind} t={endpoint_time:.6e} step={step} n={n_col + n_geo + n_fold} "
                    f"geometric={n_geo} {fold_note}point_collapse={n_col} "
                    f"survivors J_gp_min={jmin:.6e} sigma_min={smin:.6e}\n"
                )
                self.stability.points.sigma_min[0], self.stability.points.J_min[0] = smin, jmin

    def _apply_deletion_set(
        self,
        to_delete: npt.NDArray[np.bool_],
        staged: npt.NDArray[np.bool_] | None,
        *,
        step: int,
        time: float,
        dt_step: float,
        hg_failed_cells: npt.NDArray[np.int64] | None = None,
        staged_work: npt.NDArray[np.float64] | None = None,
        topology_motion: ContactTopologyInterval | None = None,
        endpoint_kick: EventKick | None = None,
        endpoint_time: float | None = None,
        mass_before: tuple[npt.NDArray[np.float64], ...] | None = None,
    ) -> None:
        """Apply the deletion at the ACCEPTED state, as ONE set.

        Each removed cell's energy is corrected by the last-interval work
        the work account attributes to it and its own update did not store:
        a staged cell adds 1/2 f_L.du, plus 1/2 f_R.du when the account's
        right force is the old-boundary one (endpoint_pending); a cell
        failed by damage, whose update stored the whole interval, subtracts
        1/2 f_R.du when it is not; f is the cell's full internal force
        (_interval_work). Then the mass rebuild (removed_kinetic, the
        element bound), the contact view (the pairs on the removed faces
        closed, the prepass of the next evaluation), the counters, the
        monitor record and the survivors' minima into the evidence cells --
        the last three only once everything before succeeded. Raises on
        failure. The enclosing commit owns rollback of these changes; the
        solver owns the preceding trial/advance and its failure handling.
        """
        endpoint_time = time + dt_step if endpoint_time is None else endpoint_time
        # this rank's shares of the removed energy by criterion: damage,
        # collapse, geometric (folds included); lanes 3-5: physical mass
        # removed by the same three criteria.
        shares = np.zeros(6)
        e_before = self.material.energy_transfers.removed_internal
        with collective_phase(self.material.comm, "removed energy calculation"):
            staged_m = (
                staged if staged is not None else np.zeros(len(self.material.gp.counts), dtype=bool)
            )
            act_before = self.material.cells.array.copy()
            deleted_now = to_delete & (act_before > 0.0)
            work = CellTransactions._removed_interval_work(
                self, deleted_now, staged_m, staged_work, dt_step
            )
            changed, n_del = delete_failed_elements(
                cells=self.material.cells,
                failed_elements=to_delete,
                energy_transfers=self.material.energy_transfers,
                se_of_elements=partial(
                    CellTransactions._compute_removed_energy, self, staged_m, shares
                ),
                tag="Deletion",
                reason="(damage point-count rule or staged geometric/collapse criterion)",
                report=(lambda text: None)
                if (self.material.comm is not None)
                else self.output.report,
                work=float(work.sum()),
            )
            shares[:3] += work
            if self.material.thermal is not None:
                self.material.thermal.remove_activity(
                    np.repeat(act_before, self.material.gp.counts),
                    self.material.gp.active_weights(self.material.cfg, self.material.cells),
                )
            # the cells that left now, at the activity the physical mass
            # carried (NodalMass.relumped assembles rho * activity), split
            # as the energy shares: damage = not staged, collapse = staged
            # and not geometric, geometric = staged and geometric (the
            # bullet folds included)
            mass_gone = np.where(deleted_now, act_before * self.mass.cell_mass, 0.0)
            geometric = self.state.geometric[0]
            m_geo = staged_m & geometric if geometric is not None else np.zeros_like(staged_m)
            shares[3] += float(np.sum(np.where(~staged_m, mass_gone, 0.0)))
            shares[4] += float(np.sum(np.where(staged_m & ~m_geo, mass_gone, 0.0)))
            shares[5] += float(np.sum(np.where(m_geo, mass_gone, 0.0)))
        CellTransactions._accumulate_removal_shares(self, e_before, shares)
        removal_event = _event_timers.ACTIVE
        if removal_event is not None:
            removal_event.mark("removed energy calculation")
        if not self.material.agreed(changed):
            if topology_motion is not None:
                self._rebuild_surface(
                    step=step,
                    time=time,
                    dt_step=dt_step,
                    topology_motion=topology_motion,
                    endpoint_step=step + 1,
                    endpoint_time=endpoint_time,
                )
            return
        self._stage_corner_force_removal(act_before)
        counts = CellTransactions._record_deletion_counts(
            self,
            deleted_now,
            staged_m,
            hg_failed_cells,
            n_del,
            e_before,
            step=step,
            endpoint_time=endpoint_time,
            removal_event=removal_event,
        )
        if removal_event is not None:
            removal_event.mark("counts")
        self._relump(step=step, time=time, dt_step=dt_step, mass_before=mass_before)
        if removal_event is not None:
            removal_event.mark("relump")
        if topology_motion is None:
            if endpoint_kick is None:
                self._rebuild_surface(
                    step=step, time=time, dt_step=dt_step, endpoint_time=endpoint_time
                )
            else:
                self._rebuild_surface(
                    step=step,
                    time=time,
                    dt_step=dt_step,
                    endpoint_kick=endpoint_kick,
                    endpoint_time=endpoint_time,
                )
        else:
            self._rebuild_surface(
                step=step,
                time=time,
                dt_step=dt_step,
                topology_motion=topology_motion,
                endpoint_step=step + 1,
                endpoint_time=endpoint_time,
            )
        CellTransactions._publish_deletion_counters(
            self, counts, step=step, endpoint_time=endpoint_time
        )
        if removal_event is not None:
            removal_event.mark("counters")

    def _record_deletions(
        self, deleted: npt.ArrayLike, staged: npt.ArrayLike, *, step: int, time: float
    ) -> None:
        """Record this rank's deleted plate cells by GLOBAL vertex ids.

        Rank-local, no collective; nothing without a record sink.
        """
        record = getattr(getattr(self, "contact", None), "record", None)
        gp = self.material.gp
        if (
            record is None
            or getattr(gp, "mat_idx", None) is None
            or getattr(gp, "offsets", None) is None
        ):
            return
        body = np.asarray(gp.mat_idx)[np.asarray(gp.offsets[:-1], dtype=int)]
        cells = np.flatnonzero(np.asarray(deleted) & (body == 0))
        if not cells.size:
            return
        geometry = self.material.geometry
        elverts, nvert = np.asarray(geometry.elverts), np.asarray(geometry.nvert)
        engine = getattr(self.contact, "engine", None)
        ids = (
            np.asarray(engine.part.mesh.vertex_ids, dtype=np.int64) if engine is not None else None
        )
        keys = [
            tuple(
                sorted(int(ids[v]) if ids is not None else int(v) for v in elverts[c, : nvert[c]])
            )
            for c in cells
        ]
        record.deletions(time, step, keys, np.asarray(staged)[cells].astype(int))

    def commit_initial_state(self, *, step: int, time: float) -> None:
        """Commit the initial state, with no trajectory to roll back to."""
        accepted = self.commit_constitutive_step(step=step, time=time, dt_step=0.0)
        if ds.reduce_max(self.material.comm, int(not accepted)):
            raise RuntimeError(
                "ABORT_TRANSACTION during initial constitutive commit: " + str(self.state.failed[0])
            )

    def _commit_plastic_and_thermal(
        self,
        thermal: AdiabaticState | None,
        proposal: ThermalProposal | None,
        activity: npt.NDArray[np.float64] | None,
    ) -> None:
        """Publish the trial's plastic work and thermal proposal."""
        with collective_phase(self.material.comm, "plastic work commit"):
            if getattr(self.material, "hg_material", [None])[0] is not None:
                self.material.hg_material[0].commit_material()
            if self.material.trial.book.get("material_hg_work_corr", 0.0):
                self.material.material_hg_work_corr[0] = _finite_accumulation(
                    self.material.material_hg_work_corr[0],
                    self.material.trial.book["material_hg_work_corr"],
                    "material-hourglass work",
                )
                self.material.trial.book["material_hg_work_corr"] = 0.0
            self.material.energy_transfers.plastic = _finite_accumulation(
                self.material.energy_transfers.plastic,
                self.material.trial.book["plastic"],
                "plastic work",
            )
            self.material.trial.book["plastic"] = 0.0
            self.material.energy_transfers.plastic_plate = _finite_accumulation(
                self.material.energy_transfers.plastic_plate,
                self.material.trial.book["plastic_plate"],
                "target plastic work",
            )
            self.material.energy_transfers.plastic_bullet = _finite_accumulation(
                self.material.energy_transfers.plastic_bullet,
                self.material.trial.book["plastic_bullet"],
                "projectile plastic work",
            )
            self.material.trial.book["plastic_plate"] = self.material.trial.book[
                "plastic_bullet"
            ] = 0.0
            points = self.material.trial.book.pop("plastic_points", None)
            if points is not None:
                accumulated = self.material.point_work[0]
                self.material.point_work[0] = (
                    points if accumulated is None else accumulated + points
                )
            if thermal is not None:
                self.material.publish_temperature(proposal, activity)  # type: ignore[arg-type]
        if self.material.cfg.thermal.dilatation:
            # The fixed SUM includes empty workers, after local publication
            # agrees.
            exchange, floors = ds.reduce_sum(
                self.material.comm,
                [proposal.exchange, proposal.floor_events],  # type: ignore[union-attr]
            )
            self.material.energy_transfers.thermal_exchange = _finite_accumulation(
                self.material.energy_transfers.thermal_exchange,
                float(exchange),
                "thermoelastic exchange",
            )
            self.material.energy_transfers.pclamp_events += int(floors)
            self.material.energy_transfers.pclamp_steps += int(floors > 0)
            self.material.memory.stats["n_pfloor"] += proposal.floor_events  # type: ignore[union-attr]

    def _commit_damage(
        self,
        res: DamageResult | None,
        release: npt.NDArray[np.float64] | None,
        hg_material: HourglassRuntime | None,
        hg_damage_release_energy: float,
        hg_truncated_work: float,
    ) -> tuple[float, float, int, int, int]:
        """Commit local damage; agree two work totals and three counts."""
        dE_dmg = 0.0
        dE_trunc = 0.0
        with collective_phase(self.material.comm, "damage commit"):
            lanes = self.material.damage.lanes
            if lanes is None:
                raise RuntimeError("damage commit requires a material point mask")
            if res is not None:
                self.material.trial.damage[0] = None
                as_array(self.material.history.damage_init.vec)[:] = res.omega
                as_array(self.material.history.damage.vec)[:] = res.D
                activity = self.material.gp.active_weights(self.material.cfg, self.material.cells)
                weights = self.material.weights.reference_weights * activity
                # Zero damage increments retain the current degradation;
                # NaN and negative increments still enter the validating
                # path.
                if np.any(res.dD != 0.0):
                    if self.material.degradation is None:
                        raise RuntimeError("damage increments require a degradation field")
                    density = (
                        release if release is not None else self.material.energy_release_density()
                    )
                    dE_dmg, _ = self.material.kernels.damage_dissip(weights, density, res.dD)
                    as_array(self.material.degradation.vec)[:] = (
                        self.material.kernels.element_degradation(
                            1.0 - res.D,
                            self.material.weights.reference_weights,
                            self.material.damage.blocks,
                        )
                    )
                dE_trunc = float(np.sum(weights * res.truncated))
            if hg_material is not None:
                dE_dmg = dE_dmg + float(hg_damage_release_energy)
                dE_trunc = dE_trunc + float(hg_truncated_work)
            n_init = int(
                np.count_nonzero((as_array(self.material.history.damage_init.vec) >= 1.0) & lanes)
            )
            damage = as_array(self.material.history.damage.vec)
            n_fail = int(np.count_nonzero(failed_points(damage) & lanes))
            n_complete = int(np.count_nonzero((damage >= D_COMPLETE) & lanes))
            if hg_material is not None:
                initialized, failed, complete = hg_material.material_damage_counts()
                n_init, n_fail, n_complete = (
                    n_init + initialized,
                    n_fail + failed,
                    n_complete + complete,
                )
        if self.material.comm is not None:
            work, truncated, initiated, failures, completions = ds.reduce_sum(
                self.material.comm, [dE_dmg, dE_trunc, n_init, n_fail, n_complete]
            )
            return float(work), float(truncated), int(initiated), int(failures), int(completions)
        return dE_dmg, dE_trunc, n_init, n_fail, n_complete

    def _begin_removal_motion(
        self,
        *,
        step: int,
        endpoint_time: float,
        dt_step: float,
        joint_removal: bool,
        to_delete: npt.NDArray[np.bool_],
    ) -> tuple[ContactTopologyInterval | None, EventKick | None]:
        """Stage the old-boundary or geometric-joint event for removal."""
        supports_split = getattr(getattr(self, "contact", None), "supports_topology_split", None)
        if supports_split is not None and supports_split():
            options: _MotionOptions = {}
            if joint_removal:
                # Geometric removal can lack a valid old-boundary right
                # force. Its joint event uses left/new maps and the
                # new-force kick.
                with collective_phase(self.material.comm, "joint removal force admission"):
                    if self.mechanics is not None and self.mechanics.event is not None:
                        raise RuntimeError("joint removal cannot retain an old-boundary event kick")
                options["joint_removal"] = to_delete
            elif self.prepare_endpoint is not None and dt_step > 0.0:
                options["capture"] = self.prepare_endpoint
            motion = self.contact.begin_topology_motion(
                endpoint_step=step + 1, endpoint_time=endpoint_time, completed_dt=dt_step, **options
            )
            if motion is None:
                raise RuntimeError("topology motion did not provide a completion token")
            return motion, getattr(motion, "kick", None)
        if self.prepare_endpoint is not None and dt_step > 0.0:
            raise RuntimeError("unsupported contact backend for a coupled event")
        return None, None

    def commit_constitutive_step(
        self, *, step: int, time: float, dt_step: float, endpoint_time: float | None = None
    ) -> bool:
        """Commit a prepared material trial and its coupled cell removals.

        Publish plastic work, damage (omega, D and element-mean
        degradation), damage dissipation sum(w Y dD), truncation counts and
        saved cell energy. The union of damage-failed and staged
        collapse/geometric cells forms one removal set, with
        mass/kinetic-energy and contact updates.

        Snapshots are taken after the constitutive trial, before
        commit-owned writes. Ordinary commits capture material/energy
        state; removal extends the image with mass, contact, velocity and
        stability. The enclosing solver owns rollback of the preceding
        trial and nodal advance.

        Preparation failures return False. Caught computational exceptions
        restore the image, set state.failed and return False. After a
        successful commit, staged output is published outside that rollback
        scope: output errors propagate rather than returning False. Return
        True after all phases complete. Rollback errors can also propagate.
        """
        self.state.committed_points[0] = None
        endpoint_time = time + dt_step if endpoint_time is None else endpoint_time
        removal_event = _event_timers.ACTIVE
        if removal_event is not None:
            removal_event.begin_step(step)
        try:
            with collective_phase(self.material.comm, "commit decision", max_count=2) as decision:
                res = self.material.trial.damage[0]
                thermal = self.material.thermal
                proposal = None
                release = None
                if thermal is not None:
                    activity = self.material.gp.active_weights(
                        self.material.cfg, self.material.cells
                    )
                    # Release is needed for ordinary damage or the explicit
                    # melt surrogate. No second geometry pass on unchanged
                    # cold lanes.
                    if res is not None and (
                        np.any(res.dD != 0.0)
                        or self.material.cfg.thermal.dilatation
                        or np.any(
                            thermal.room
                            + (thermal.thermal_energy_density + thermal.pending) / thermal.capacity
                            >= thermal.melt
                        )
                    ):
                        release = self.material.energy_release_density()
                    proposal = self.material.prepare_temperature(
                        activity, damage=res, release=release
                    )
                    res = proposal.damage
                to_delete: npt.NDArray[np.bool_] | None = (
                    self.material.kernels.element_failure(
                        failed_points(res.D),
                        self.material.damage.blocks,
                        min_failed_points=self.material.damage.failure_counts,
                    )
                    if (res is not None and self.material.cfg.limits.enable_element_deletion)
                    else None
                )
                # the hexahedra's terms from the step's TRIAL (before it is
                # committed): the cells whose 8 points the element-failure
                # rule removes, the points' damage release and truncated
                # energy
                hg_material = getattr(self.material, "hg_material", [None])[0]
                hg_failed_cells, hg_damage_release_energy, hg_truncated_work = (
                    hg_material.material_commit_terms(
                        self.material,
                        deletion=bool(self.material.cfg.limits.enable_element_deletion),
                    )
                    if hg_material is not None
                    else (np.zeros(0, dtype=np.int64), 0.0, 0.0)
                )
                if len(hg_failed_cells):
                    if to_delete is None:
                        to_delete = np.zeros(len(self.material.gp.counts), dtype=bool)
                    to_delete = to_delete.copy()
                    to_delete[hg_failed_cells] = True
                staged, staged_work = self.state.staged[0], self.state.staged_work[0]
                if staged is not None:
                    to_delete = staged if to_delete is None else (to_delete | staged)
                decision[0] = to_delete is not None and bool(
                    np.any(to_delete & (self.material.cells.array > 0.0))
                )
                geometric = self.state.geometric[0]
                decision[1] = (
                    self.state.geometric_joint[0]
                    and geometric is not None
                    and bool(np.any(geometric & (self.material.cells.array > 0.0)))
                )
                snap = self.snapshot(full=False)
            removal_pending = bool(decision[0])
            joint_removal = bool(decision[1])
            if removal_event is not None:
                removal_event.decide(removal_pending, step)
            if removal_pending:
                with collective_phase(self.material.comm, "deletion snapshot"):
                    # Every rank participates, including ranks without a
                    # local removal mask.
                    removal_mask = (
                        to_delete
                        if to_delete is not None
                        else np.zeros(len(self.material.gp.counts), dtype=bool)
                    )
                    snap = CellTransactions._extend_deletion_snapshot(self, snap)
                if removal_event is not None:
                    removal_event.mark("snapshot")
        except Exception as exc:
            self.state.failed[0] = f"{type(exc).__name__}: {exc}"
            if removal_event is not None:
                removal_event.close(_event_timers.OUTCOME_FAILED)
            return False  # no owner has been mutated
        if removal_pending:
            # Stage every output line until the transaction succeeds.
            pending: list[tuple[str, str]] = []
            self.output.pending[0] = pending
        topology_motion = None
        endpoint_kick = None
        try:
            CellTransactions._commit_plastic_and_thermal(
                self, thermal, proposal, activity if thermal is not None else None
            )
            if self.material.cfg.limits.enable_damage:
                dE_dmg, dE_trunc, n_init, n_fail, n_complete = CellTransactions._commit_damage(
                    self, res, release, hg_material, hg_damage_release_energy, hg_truncated_work
                )
            if removal_event is not None:
                removal_event.mark("material commit")
            if removal_pending:
                topology_motion, endpoint_kick = CellTransactions._begin_removal_motion(
                    self,
                    step=step,
                    endpoint_time=endpoint_time,
                    dt_step=dt_step,
                    joint_removal=joint_removal,
                    to_delete=removal_mask,
                )
                if removal_event is not None:
                    removal_event.mark("begin")
            with collective_phase(self.material.comm, "commit energy-transfer publication"):
                if self.material.cfg.limits.enable_damage:
                    self.material.energy_transfers.damage = _finite_accumulation(
                        self.material.energy_transfers.damage, dE_dmg, "damage release"
                    )
                    self.material.energy_transfers.damage_truncated = _finite_accumulation(
                        self.material.energy_transfers.damage_truncated,
                        dE_trunc,
                        "truncated fracture energy",
                    )
                    self.material.trial.damage_stats["n_initiated"] = n_init
                    self.material.trial.damage_stats["n_failed"] = n_fail
                    self.material.trial.damage_stats["n_complete"] = n_complete
                self.state.staged[0] = self.state.staged_work[0] = None
                self.material.trial.excluded[0] = None
            if removal_event is not None:
                removal_event.mark("energy transfers")
            if removal_pending:
                self._apply_deletion_set(
                    removal_mask,
                    staged,
                    step=step,
                    time=time,
                    dt_step=dt_step,
                    hg_failed_cells=hg_failed_cells,
                    staged_work=staged_work,
                    topology_motion=topology_motion,
                    endpoint_kick=endpoint_kick,
                    endpoint_time=endpoint_time,
                    mass_before=(snap["mass"]["mlump"], snap["mass"]["physical_mass"]),
                )
                if removal_event is not None:
                    removal_event.mark("deletion set")
            self.state.survivors[0] = None
            self.state.geometric[0] = None
            self.state.geometric_joint[0] = False
            if (
                self.material.cfg.distortion.delete_collapsed_elements
                or self.material.cfg.distortion.enable_geometric_erosion
            ):
                with collective_phase(self.material.comm, "committed energy snapshot"):
                    self.state.committed_energy[0] = self.material.energy_per_element(
                        self.state.committed_points
                    )
            if removal_event is not None:
                removal_event.mark("energy snapshot")
            if removal_pending:
                self._fault("after_prepass", step=step)
        except Exception as exc:
            self.output.pending[0] = None  # the staged record is discarded with the transaction
            with collective_phase(self.material.comm, "commit rollback"):
                self.restore(snap)
            self.state.failed[0] = f"{type(exc).__name__}: {exc}"
            print(f"[Deletion] transaction failed and was rolled back: {self.state.failed[0]}")
            if removal_event is not None:
                removal_event.close(_event_timers.OUTCOME_ROLLBACK)
            return False
        if removal_pending:
            # the commit succeeded and every owner is at n+1: publish its
            # record, in order, OUTSIDE the rollback. The contract is
            # exact: computation failures are isolated until publication; a
            # failure of the publication itself (stdout, the monitor file)
            # cannot be rolled back and propagates.
            with collective_phase(self.material.comm, "committed record publication"):
                if topology_motion is not None:
                    self.contact.publish_topology_records()
                self.output.pending[0] = None
                for kind, text in pending:
                    if kind == "print":
                        print(text)
                    else:
                        self.output.monitor.write(text)
                self.output.monitor.flush()
        if removal_event is not None:
            removal_event.close(_event_timers.OUTCOME_COMMIT)
        return True


def _hg_state_references(material: ConstitutiveRuntime) -> _HourglassReferences | None:
    """Return material-hourglass (runtime, state, trial), or None."""
    hg = getattr(material, "hg_material", [None])[0]
    g = hg.material_group() if hg is not None else None
    if g is None or g["runtime"] is None:
        return None
    return g["runtime"], g["runtime"].state, g["runtime"].trial


def _restore_hg_state(refs: _HourglassReferences | None) -> None:
    if refs is not None:
        runtime, state, trial = refs
        runtime.state, runtime.trial = state, trial


def _collapse_metrics(
    stability: StabilityRuntime, material: ConstitutiveRuntime
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return (smallest stretch, det F) per point for collapse staging.

    Module level, so namespace runtimes (the tests' unbound calls) and
    points without the cell cache read the points' own metrics, from their
    own state.
    """
    eff: tuple[npt.NDArray[np.float64], ...] | None = getattr(
        stability.points, "collapse_minima", [None]
    )[0]
    if eff is not None:
        return eff
    return stability.points.svd.S[0][:, 2], material.kinematics.J[0]


def restore_record(
    obj: ContactAccounting | ContactState | ContactTopology | InactiveTopology,
    snap_obj: ContactAccounting | ContactState | ContactTopology | InactiveTopology,
) -> None:
    """Restore a separate record image while preserving compatible holders.

    Generic dict/list/set fields and matching-shape/dtype arrays are
    updated in place; other fields are rebound. Nested members are assigned
    from the caller's image, without another deepcopy or an arbitrary alias
    guarantee. ContactState delegates to its own restore implementation.
    """
    from imppy.contact.state import ContactState, restore_contact_state

    if isinstance(obj, ContactState):
        restore_contact_state(obj, snap_obj)  # type: ignore[arg-type]
        return
    for f in dataclasses.fields(obj):
        cur = getattr(obj, f.name)
        new = getattr(snap_obj, f.name)
        if isinstance(cur, dict):
            cur.clear()
            cur.update(new)
        elif isinstance(cur, list):
            cur[:] = new
        elif isinstance(cur, set):
            cur.clear()
            cur.update(new)
        elif (
            isinstance(cur, np.ndarray)
            and isinstance(new, np.ndarray)
            and cur.shape == new.shape
            and cur.dtype == new.dtype
        ):
            cur[...] = new
        else:
            object.__setattr__(obj, f.name, new)
