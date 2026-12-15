"""Numerical and deferred discrete work, distinct from constitutive work.

Internal work is 0.5*(f_n + f_next).du_n; CORNER_FORCE has the opposite
sign. Interval vectors are staged after drift, but work becomes pending
only after the accepted cell/rotation commit. MPI batches native owned-DOF
products: all ranks, including the empty master, must execute the same
completion calls.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt

from imppy.fem.fields import as_array
from imppy.mpi import distributed as ds

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import TypedDict, Unpack

    from mpi4py.MPI import Intracomm

    from imppy.config import Config
    from imppy.constitutive.energy import EnergyTransfers
    from imppy.fem.fields import ArrayVector
    from imppy.fem.forces import ForceAssembler
    from imppy.geometry.mesh import GmshMesh
    from imppy.mpi.parallel import PhysicalVector
    from imppy.regncontrol.distortion_control import DistortionControlState

    class _LocalObservations(TypedDict, total=False):
        sums: tuple[float, ...]
        prepare_sums: "Callable[[], Iterable[float]] | None"


class BarrierField(NamedTuple):
    """Physical barrier force used for endpoint work."""

    vec: "PhysicalVector"


def InnerProduct(first: "ArrayVector | None", second: "ArrayVector") -> float:
    """Preserve the vector owner's product without eager FEM imports."""
    if first is None:
        raise ValueError("missing force for an active work channel")
    portable = getattr(first, "_imppy_inner_product", None)
    if portable is not None:
        return float(portable(second))
    return float(np.dot(as_array(first), as_array(second)))


def _endpoint_mean(values: tuple[float, ...]) -> float:
    """Finite trapezoid of two endpoint dot products, in joules.

    Keep ordinary addition order; half-scale first only when a finite large
    endpoint sum overflows. Refuse invalid work before changing any
    account.
    """
    first, second = map(float, values)
    value = 0.5 * (first + second)
    if math.isfinite(value):
        return value
    if math.isfinite(first) and math.isfinite(second):
        value = 0.5 * first + 0.5 * second
        if math.isfinite(value):
            return value
    raise FloatingPointError("nonfinite endpoint work")


def _book_dissipation(
    energy_transfers: "EnergyTransfers", channel: str, target: str, increment: float
) -> None:
    # Keep signed arithmetic. Gross negative increments cannot disappear
    # through subsequent positive work or cancellation in the
    # energy-transfer totals.
    if not math.isfinite(increment):
        energy_transfers.numerical_nonfinite += 1
    elif increment < 0.0:
        key = channel + "_injection"
        setattr(energy_transfers, key, getattr(energy_transfers, key) - increment)
    setattr(energy_transfers, target, getattr(energy_transfers, target) + increment)


class NumericalDissipation(NamedTuple):
    bulk: float | None
    strain_rate_viscosity: float | None
    hourglass: float | None

    @property
    def total(self) -> float:
        value = 0.0
        for increment in self:
            if increment is not None:
                value += increment
        return value


@dataclass(frozen=True, slots=True)
class NumericalWork:
    """Book trial powers now; the driver disposes of accepted intervals.

    Each enabled channel is integrated and booked before the next is
    evaluated, retaining that ordering even if an integration raises. Only
    work accounts and their diagnostic histories change here, not
    nodal/material fields. Collective methods must be entered by all MPI
    ranks; the caller owns rollback.
    """

    cfg: "Config"
    energy_transfers: "EnergyTransfers"
    graph: "ForceAssembler"
    mesh: "GmshMesh | None"
    measure: object
    comm: "Intracomm | None" = None
    # Cumulative viscous-hourglass work [J], total and projectile share.
    # Viscous mode records its booked P*dt; physical mode records closed
    # wedge force work. Material mode keeps a left-endpoint wedge estimate,
    # which can differ from the force trapezoid booked in
    # energy_transfers.artif/hourglass.
    hourglass_total: list = field(default_factory=lambda: [0.0, 0.0], compare=False, repr=False)
    # the physical law's diagnostics [J], each with its bullet share:
    # cumulative kernel work, plastic dissipation, damage/deletion release
    # and return bias, and the stored energy at the last recorded level
    hourglass_physical: list = field(default_factory=lambda: [0.0] * 10, compare=False, repr=False)

    def integrate_step(
        self,
        dt_step: float,
        *,
        bulk_power: float | None = None,
        bulk_power_local: float | None = None,
        hourglass_power_local: tuple[float, ...] | None = None,
    ) -> NumericalDissipation:
        """Estimate the coming step's power, not trapezoidal force work.

        The bulk channel books the opening half 1/2 dt_step P_n of the
        level-n force's power, the weight of the following increment in the
        kick; the closing half 1/2 dt_prev P_n is booked when the work
        account closes the preceding interval
        (DeferredWork.complete_previous), which also reduces P_n
        (bulk_power, global). The other channels are left-endpoint
        estimates, P_n dt_step.
        """
        bulk = strain_rate_viscosity = hourglass = None
        if self.cfg.regularization.enable_bulk_visc:
            if bulk_power is not None:
                power = bulk_power
            elif bulk_power_local is None:
                power = self.graph.integrate_power("bulk", self.mesh, self.measure, self.comm)
            else:
                # Captured at u_n/v_old by the same force traversal. Reduce
                # only here, on the MPI thread, before booking this
                # channel.
                power = (
                    ds.reduce_sum(self.comm, bulk_power_local)
                    if self.comm is not None
                    else bulk_power_local
                )
            bulk = 0.5 * float(power) * dt_step
            _book_dissipation(self.energy_transfers, "bulk", "visc", bulk)
        if self.cfg.regularization.enable_strain_rate_viscosity:
            strain_rate_viscosity = (
                float(
                    self.graph.integrate_power(
                        "strain_rate_viscosity", self.mesh, self.measure, self.comm
                    )
                )
                * dt_step
            )
            _book_dissipation(
                self.energy_transfers, "strain_rate_viscosity", "artif", strain_rate_viscosity
            )
            # A separately reported share of artif, never added to it
            # again.
            self.energy_transfers.strain_rate_viscosity += strain_rate_viscosity
        if (
            hourglass_power_local is not None
            and self.cfg.regularization.hourglass_control != "physical"
        ):
            # the one-point element's hourglass control: its power captured
            # with the force at u_n, v_{n-1/2} (a_h sum |q|^2 per cell,
            # >= 0), booked at the left endpoint (total, the bullet cells'
            # share): one reduction for both
            local = [float(hourglass_power_local[0]), float(hourglass_power_local[1])]
            power, bullet = ds.reduce_sum(self.comm, local) if self.comm is not None else local
            one_point = float(power) * dt_step
            if self.cfg.regularization.hourglass_control == "viscous":
                _book_dissipation(self.energy_transfers, "hourglass", "artif", one_point)
                self.energy_transfers.hourglass += one_point  # the hourglass share of artif
                hourglass = one_point if hourglass is None else hourglass + one_point
            # Under 'material' the wedges' force rides the deferred
            # trapezoid; this left-point estimate is retained only as a
            # diagnostic. Under 'physical', record_hourglass_interval
            # instead records its closed trapezoid in the same reduction as
            # the hexahedron account.
            if math.isfinite(one_point):
                self.hourglass_total[0] += one_point  # mode-specific work diagnostic, as above
                self.hourglass_total[1] += float(bullet) * dt_step  # its projectile part
        return NumericalDissipation(bulk, strain_rate_viscosity, hourglass)

    def record_hourglass_interval(
        self, physical_local: npt.NDArray[np.float64], viscous_work_local: npt.NDArray[np.float64]
    ) -> None:
        """Record physical hourglass diagnostics over the CLOSED interval.

        This updates diagnostics and injection totals, not the primary
        artificial-work total: DeferredWork books the published-force
        trapezoid in numerical_work, beside the internal work. A negative
        plastic dissipation or release is an injection (none by
        construction: 1/2 (1 - chi^2) S_t^T W0 C^-1 S_t >= 0, and activity
        and 1 - D never grow). Called before the accepted-accounting
        snapshot.
        """
        # Carry shape errors through the same reduction so a malformed
        # contribution cannot strand peers or shift the channel boundary.
        local = np.zeros(13)
        if physical_local.shape == (10,) and viscous_work_local.shape == (2,):
            local[:10] = physical_local
            local[10:12] = viscous_work_local
        else:
            local[12] = 1.0
        totals = ds.reduce_sum(self.comm, local)
        if totals[12]:
            raise ValueError(
                "physical hourglass account needs ten kernel and two viscous-work channels"
            )
        values = totals[:12].tolist()
        if not all(math.isfinite(v) for v in values):
            self.energy_transfers.numerical_nonfinite += 1
            return
        for increment in (values[2], values[4], values[10]):
            if increment < 0.0:
                self.energy_transfers.hourglass_injection -= increment
        for i in range(8):
            self.hourglass_physical[i] += values[i]
        self.hourglass_physical[8:10] = values[8:10]
        self.hourglass_total[0] += values[10]
        self.hourglass_total[1] += values[11]

    def book_barrier(
        self,
        form: "BarrierField | None",
        increment: "PhysicalVector",
        *,
        state: "DistortionControlState",
        dt_step: float,
        mesh_length: float,
    ) -> None:
        """Book signed barrier work and its a-posteriori dt warning."""
        if state.force_live[0]:
            self._book_barrier(
                InnerProduct(None if form is None else form.vec, increment),
                state,
                dt_step,
                mesh_length,
            )

    def contact_increment(
        self,
        force: "PhysicalVector",
        increment: "PhysicalVector",
        barrier: "BarrierField | None",
        *,
        state: "DistortionControlState",
        dt_step: float,
        mesh_length: float,
    ) -> float:
        """Compute contact and optional barrier work on one increment."""
        if self.comm is None:
            value = float(InnerProduct(force, increment))
            self.book_barrier(
                barrier, increment, state=state, dt_step=dt_step, mesh_length=mesh_length
            )
            return value
        pairs: list[tuple[PhysicalVector | None, PhysicalVector]] = [(force, increment)]
        if state.force_live[0]:
            pairs.append((None if barrier is None else barrier.vec, increment))
        values = ds.inner_products(self.comm, pairs)
        if state.force_live[0]:
            self._book_barrier(values[1], state, dt_step, mesh_length)
        return values[0]

    def _book_barrier(
        self, work: float, state: "DistortionControlState", dt_step: float, mesh_length: float
    ) -> None:
        self.energy_transfers.dc += -work
        if state.barrier_stiffness_ratio[0] > 0.0 and dt_step > 2.0 / math.sqrt(
            state.barrier_stiffness_ratio[0]
            * self.cfg.properties.c_wave**2
            / max(mesh_length, 1e-12) ** 2
            + 1e-30
        ):
            print(
                f"  WARNING DC: dt_step={dt_step:.3e} exceeds the a-posteriori "
                f"barrier-oscillator bound (stiffness ratio {state.barrier_stiffness_ratio[0]:.2f})"
            )


@dataclass(slots=True)
class DeferredWork:
    """Close accepted intervals when their endpoint force is known.

    internal_force_prev is the opening positive internal-force vector [N];
    displacement_increment is the accepted drift [m], not the nodal
    position. stage_interval copies these vectors; accept_interval marks
    their work pending. complete_previous closes the force trapezoid at the
    next assembly.

    internal_work accumulates that trapezoidal work [J]. balance subtracts
    the stored-energy change and bulk-viscous work only; residual() also
    subtracts plastic, damage, removal, thermal and material-hourglass
    terms. Solver checkpoints, rather than interval staging, own rollback
    snapshots.
    """

    energy_transfers: "EnergyTransfers"
    corner_force_stats: dict
    dc_pending: list[tuple[float, float, float] | None]
    kc_pending: list[tuple[float, float, float] | None]
    internal_force_prev: "PhysicalVector"
    displacement_increment: "PhysicalVector"
    prev_corner_force_vector: "PhysicalVector"
    pending: bool = False
    corner_force_pending: bool = False
    strain_energy_prev: float = 0.0
    strain_energy_inc: float = 0.0
    bulk_visc_work_inc: float = 0.0
    internal_work: float = 0.0
    balance: float = 0.0
    comm: "Intracomm | None" = None

    # Removed endpoint forces complete the PRE-removal interval, while the
    # surviving force starts the next one. These two global scalar terms
    # are transaction state, not extra physical dissipation or shared nodal
    # fields.
    corner_force_removal_work: float = 0.0
    corner_force_removed_potential: float = 0.0
    # the separate hourglass force's trapezoid, booked in
    # energy_transfers.artif beside the internal work: the force at the
    # opening endpoint (allocated on first use), whether an interval of it
    # is pending, its cumulative work [J]
    hourglass_force: "PhysicalVector | None" = None
    hourglass_pending: bool = False
    # the named channel material_hg_work_corr [J]: the hexahedra's
    # published-minus-point work (the enhanced residual of the published,
    # damaged stress), a list shared with
    # ConstitutiveRuntime.material_hg_work_corr
    material_hg_work_corr: list[float] = field(default_factory=lambda: [0.0])
    hourglass_booked: float = 0.0
    # The first pre-event internal force closes the interval that reached
    # this endpoint; later same-clock topology changes must not replace it.
    endpoint_force: "PhysicalVector | None" = None
    endpoint_pending: bool = False
    # Bulk-viscous power [W]: the staged pre-event endpoint evaluation's
    # (rank-local), and the global power of the evaluation that closed the
    # last interval, which also opens the next one (None until reduced)
    endpoint_bulk: float = 0.0
    bulk_level: float | None = None
    # Closed-level residual evidence [J], detached from the next trial's
    # work.
    residual_abs_max: float = 0.0
    residual_max_at: tuple | None = None
    residual_last_at: tuple | None = None
    residual_levels: int = 0
    residual_nonfinite: bool = False

    @classmethod
    def build(
        cls,
        vector: "PhysicalVector",
        *,
        energy_transfers: "EnergyTransfers",
        corner_force_stats: dict[str, float],
        dc_pending: list[tuple[float, float, float] | None],
        kc_pending: list[tuple[float, float, float] | None],
        comm: "Intracomm | None" = None,
    ) -> "DeferredWork":
        internal_force_prev, displacement_increment, corner_force_vector = (
            vector.CreateVector() for _ in range(3)
        )
        corner_force_vector[:] = 0.0
        return cls(
            energy_transfers,
            corner_force_stats,
            dc_pending,
            kc_pending,
            internal_force_prev,
            displacement_increment,
            corner_force_vector,
            comm=comm,
        )

    def stage_interval(
        self,
        internal_force: "PhysicalVector",
        displacement_increment: "PhysicalVector",
        hourglass: "PhysicalVector | None" = None,
    ) -> None:
        """Copy the opening force and accepted drift for delayed work."""
        self.internal_force_prev.data = internal_force
        self.displacement_increment.data = displacement_increment
        if hourglass is not None:
            if self.hourglass_force is None:
                self.hourglass_force = self.internal_force_prev.CreateVector()
            self.hourglass_force.data = hourglass
            self.hourglass_pending = True

    def stage_event_force(self, force: "PhysicalVector", bulk: float = 0.0) -> None:
        """Retain the first pre-event endpoint until its interval ends."""
        if self.endpoint_pending:
            return
        endpoint = self.endpoint_force
        if endpoint is None:
            endpoint = self.internal_force_prev.CreateVector()
        endpoint.data = force
        self.endpoint_force = endpoint
        self.endpoint_bulk = float(bulk)
        self.endpoint_pending = True

    def accept_interval(self, strain_energy: float, bulk_visc_work_inc: float) -> None:
        """Accept stored strain energy [J] and internal-vector dissipation.

        Supported force modes include bulk viscosity there; hourglass is a
        separate RHS and must not be removed from this work-balance
        residual.
        """
        self.strain_energy_inc = strain_energy - self.strain_energy_prev
        self.bulk_visc_work_inc = bulk_visc_work_inc
        self.pending = True
        self.strain_energy_prev = strain_energy

    def _book_hourglass(self, values: tuple[float, ...]) -> float:
        # the work done ON the hourglass control: its force enters the
        # momentum right-hand side with a plus sign
        value = -_endpoint_mean(values)
        self.energy_transfers.artif += value
        self.energy_transfers.hourglass += (
            value  # the hourglass share of artif ('physical'; the wedges under 'material')
        )
        self.hourglass_booked += value
        self.hourglass_pending = False
        return value

    def _book_internal(self, values: tuple[float, ...]) -> float:
        value = _endpoint_mean(values)
        self.internal_work += value
        self.balance += value - self.strain_energy_inc - self.bulk_visc_work_inc
        if self.pending:
            self.endpoint_pending = False
        self.pending = False
        return value

    @property
    def corner_force_active(self) -> bool:
        return (
            self.corner_force_stats["n_pairs_step"] > 0
            or self.corner_force_stats["n_pairs_prev"] > 0
            or self.corner_force_removed_potential != 0.0
            or self.corner_force_removal_work != 0.0
        )

    def stage_corner_force_removal(
        self, force_local: npt.NDArray[np.float64], potential_local: float
    ) -> None:
        """Sum owned-element contributions; never owner-filter local force.

        Staged until the interval is accepted and its endpoint work
        completed. CellTransactions snapshots these scalars before any
        activity mutation.
        """
        with ds.collective_phase(self.comm, "CORNER_FORCE removal work"):
            correction = (
                -0.5 * float(np.dot(force_local, as_array(self.displacement_increment)))
                if self.corner_force_pending
                else 0.0
            )
            values = np.asarray([correction, potential_local])
            if not np.all(np.isfinite(values)) or potential_local < 0.0:
                raise ValueError("nonfinite CORNER_FORCE removal work/potential")
            if not self.corner_force_pending and potential_local != 0.0:
                raise ValueError("CORNER_FORCE potential removal without an interval endpoint")
        correction, potential = ds.reduce_sum(self.comm, values)
        self.corner_force_removal_work += float(correction)
        self.corner_force_removed_potential += float(potential)

    def _endpoint_products(
        self,
        pairs: "Iterable[tuple[ArrayVector | None, PhysicalVector]]",
        **observations: "Unpack[_LocalObservations]",
    ) -> tuple[float, ...]:
        """Keep local owner hooks and order; MPI retains its batch."""
        if self.comm is not None:
            packet = pairs if isinstance(pairs, (list, tuple)) else tuple(pairs)
            return ds.inner_products(self.comm, packet, **observations)
        extra: tuple[float, ...] = ()
        if observations:
            sums, prepare = observations["sums"], observations["prepare_sums"]
            extra = tuple(map(float, sums if prepare is None else prepare()))
            if len(extra) != len(sums):
                raise ValueError("local SUM producer returned the wrong shape")
        return tuple(float(InnerProduct(a, b)) for a, b in pairs) + extra

    def complete_corner_force(self, force: "PhysicalVector") -> float:
        # Delay endpoint lookup until the product batch is consumed.
        pairs = (
            (endpoint, self.displacement_increment)
            for endpoint in (self.prev_corner_force_vector, force)
        )
        values = self._endpoint_products(pairs)
        return self._book_corner_force(values)

    def _book_corner_force(self, values: tuple[float, ...]) -> float:
        value = -_endpoint_mean(values)
        if self.corner_force_removal_work:
            value += self.corner_force_removal_work
        self.energy_transfers.corner_force += value
        if self.corner_force_removed_potential:
            self.corner_force_stats["E_removed"] += self.corner_force_removed_potential
        self.corner_force_removal_work = self.corner_force_removed_potential = 0.0
        return value

    def complete_previous(
        self,
        force: "PhysicalVector",
        corner_force_vector: "ArrayVector",
        *,
        corner_force_enabled: bool,
        sums: tuple[float, ...] = (),
        prepare_sums: Callable[..., Any] | None = None,
        hourglass: "PhysicalVector | None" = None,
        bulk: float | None = None,
        dt_previous: float = 0.0,
    ) -> tuple[float, ...]:
        """Close work and return optional SUM observations at its endpoint.

        A local producer runs only when an interval is pending, before
        energy-transfer mutation and inside the distributed product
        packet's failure agreement. hourglass, when given, is the separate
        force from physical hexahedra and/or viscous wedges under
        physical/material control. Its trapezoid closes in the same packet
        (no extra collective). bulk, when given, is this evaluation's local
        bulk-viscous power: reduced in the same packet (with the staged
        pre-event endpoint's), it books the closing half 1/2 dt_previous P
        of the interval with the power of the force that closes it, and is
        kept in bulk_level for the opening half of the next interval.
        """
        extra: tuple[float, ...] = ()
        self.bulk_level = None
        if self.pending:
            closing = (
                ()
                if bulk is None
                else ((bulk, self.endpoint_bulk) if self.endpoint_pending else (bulk,))
            )
            if closing:
                sums = tuple(sums) + closing
                if prepare_sums is not None:
                    producer = prepare_sums

                    def prepare_sums() -> tuple[float, ...]:
                        return tuple(producer()) + closing

            closing_force = self.endpoint_force if self.endpoint_pending else force
            with_corner_force = (
                corner_force_enabled and self.corner_force_pending and self.corner_force_active
            )
            with_hg = hourglass is not None and self.hourglass_pending
            pairs: list[tuple[ArrayVector | None, PhysicalVector]] = [
                (self.internal_force_prev, self.displacement_increment),
                (closing_force, self.displacement_increment),
            ]
            if with_corner_force:
                pairs.extend(
                    [
                        (self.prev_corner_force_vector, self.displacement_increment),
                        (corner_force_vector, self.displacement_increment),
                    ]
                )
            if with_hg:
                pairs.extend(
                    [
                        (self.hourglass_force, self.displacement_increment),
                        (hourglass, self.displacement_increment),
                    ]
                )
            values = self._endpoint_products(pairs, sums=sums, prepare_sums=prepare_sums)
            end = len(values) - len(closing)
            if closing:
                self.bulk_level = float(values[end])
                half = 0.5 * dt_previous * float(values[-1])
                _book_dissipation(self.energy_transfers, "bulk", "visc", half)
                self.bulk_visc_work_inc += half
            self._book_internal(values[:2])
            if with_corner_force:
                self._book_corner_force(values[2:4])
            if with_hg:
                self._book_hourglass(values[len(pairs) - 2 : len(pairs)])
            extra = values[len(pairs) : end]
        if corner_force_enabled:
            if self.corner_force_active:
                self.prev_corner_force_vector.data = corner_force_vector
            self.corner_force_stats["n_pairs_prev"] = self.corner_force_stats["n_pairs_step"]
            self.corner_force_pending = True
        return extra

    def complete_cross(self, channel: str, dt: float | None = None) -> float:
        """Close the pending DC/KC impulse work for its accepted drift.

        The pending tuple already includes that drift's timestep. Keep the
        declared dt argument/tuple layout, but do not retime completed work
        with the following offered increment. This is an account closure,
        not a general rotational or nonlinear trajectory-stability proof.
        """
        cell = self.dc_pending if channel == "dc" else self.kc_pending
        pending = cell[0]
        if pending is None:
            raise ValueError("cannot close an absent impulse interval")
        wxc, wxf, _dt_previous = pending
        value = 0.5 * wxc - 0.5 * wxf
        setattr(self.energy_transfers, channel, getattr(self.energy_transfers, channel) + value)
        cell[0] = None
        return value

    def discard(self) -> None:
        """Discard uncommitted state; never invent a completed interval."""
        self.pending = self.corner_force_pending = self.hourglass_pending = (
            self.endpoint_pending
        ) = False
        self.corner_force_removal_work = self.corner_force_removed_potential = (
            self.endpoint_bulk
        ) = 0.0
        self.bulk_level = None
        self.kc_pending[0] = self.dc_pending[0] = None

    def residual(self) -> float:
        """Return the combined work split error."""
        return (
            self.balance
            - self.energy_transfers.plastic
            - self.energy_transfers.damage
            - self.energy_transfers.removed_internal
            - self.energy_transfers.thermal_exchange
            - self.material_hg_work_corr[0]
        )

    def record_residual(self, *, step: int, time: float) -> None:
        """Sample only after endpoint work closes, before the next update.

        All terms are already global. Atomic solver checkpoints include
        these scalars; no vector read or communication is added to an
        increment.
        """
        level = (int(step), float(time))
        if level[0] == 0 or level == self.residual_last_at:
            return
        if self.pending:
            raise RuntimeError("residual evidence requires completed endpoint work")
        value = abs(float(self.residual()))
        self.residual_levels += 1
        self.residual_last_at = level
        if not math.isfinite(value):
            self.residual_nonfinite = True
        elif self.residual_max_at is None or value > self.residual_abs_max:
            self.residual_abs_max, self.residual_max_at = value, level
