"""Reported quantities that fill impact_monitor.txt and run_status.json.

Readers of physical state, with explicit time-level and ownership
contracts. Probes may maintain reusable scratch and perform MPI reductions;
they do not update material/contact histories or book physical work.
Results include scalar values and structured observations. Run-status
assessments belong to reporting.output; these readers do not accept time
steps.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt

from imppy.fem.fields import as_array
from imppy.mpi import distributed as ds

if TYPE_CHECKING:
    from mpi4py.MPI import Intracomm

    from imppy.config import Config
    from imppy.fem.fields import ArrayVector, NodalField, NumpyVec
    from imppy.fem.gauss_points import GpState
    from imppy.fem.mass import NodalMass
    from imppy.fem.runtime import ElementMeasures
    from imppy.geometry.mesh import GmshMesh
    from imppy.mpi.parallel import PhysicalVector
    from imppy.reporting.monitoring import EqvPlastStrainIntegral

    _Velocity = npt.NDArray[np.float64] | ArrayVector | NumpyVec


# -------------------------------------------------------------------------
# kinetic energy, by region
# -------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class PlateDispProbe:
    """Live plate-wide dishing [m], independent of the fixed point probe.

    Reference vertex membership uses non-projectile nodes in
    component-major nodal-vector ordering. No displacement is cached. MPI
    uses the empty-part contribution of minus infinity and performs one
    maximum reduction. Only a globally empty plate is reported as zero.
    """

    displacement: NodalField
    z_dofs: np.ndarray
    comm: Intracomm | None = None

    @classmethod
    def build(
        cls,
        displacement: NodalField,
        bullet_indices: npt.NDArray[np.int64],
        n_vertices: int,
        *,
        comm: Intracomm | None = None,
    ) -> PlateDispProbe:
        if (
            type(n_vertices) is int
            and n_vertices >= 0
            and type(bullet_indices) is np.ndarray
            and bullet_indices.ndim == 1
            and bullet_indices.dtype == np.int64
        ):
            plate = np.ones(n_vertices, dtype=bool)
            # Set difference ignores out-of-range IDs; never wrap negative
            # ones.
            plate[bullet_indices[(bullet_indices >= 0) & (bullet_indices < n_vertices)]] = False
            dofs = np.flatnonzero(plate).astype(np.int64, copy=False) + 2 * n_vertices
        else:
            dofs = (
                np.setdiff1d(
                    np.arange(n_vertices, dtype=np.int64),
                    np.asarray(list(bullet_indices), dtype=np.int64),
                )
                + 2 * n_vertices
            )
        return cls(displacement, dofs, comm)

    def u3_max(self) -> float:
        error = ""
        try:
            value = self.local_max()
        except Exception as exc:
            if self.comm is None:
                raise
            value = -np.inf
            error = f"rank {self.comm.rank}: {type(exc).__name__}: {exc}"
        if self.comm is not None:
            value, failed = ds.reduce_max(self.comm, [value, float(bool(error))])
            if failed:
                errors = self.comm.allgather(error)
                ds.COMMUNICATION.mpi["allgather"] += 1
                raise RuntimeError(
                    "plate maximum observation: " + "; ".join(e for e in errors if e)
                )
        return 0.0 if value == -np.inf else float(value)

    def local_max(self) -> float:
        return plate_max_disp_z(self.displacement, self.z_dofs)


def _mean_eqv_plast_strain(num: float, volume: float) -> float:
    """Normalize a probe integral with a validated reference volume."""
    value = num / volume
    if not np.isfinite(value) or value < -1e-12:
        raise RuntimeError(
            f"mean_probe_eqv_plast_strain is invalid: numerator={num!r}, value={value!r}"
        )
    return max(value, 0.0)


@dataclass(frozen=True, slots=True)
class EqvPlastStrainProbe:
    """Equivalent-plastic-strain average on a fixed reference region.

    The numerator reads the live equivalent-plastic-strain field. The
    volume and mask do not depend on displacement, damage or cell activity:
    deletion changes activity, not this reference mesh. Rebuild this object
    if the mesh, mask or quadrature changes. No solution value is cached.
    The production driver supplies a prepared reference integral that reads
    live EQP by a local array dot on both kernel paths. Direct callers can
    instead supply the optional integral callback. The MPI observation
    packs a failure bit with its numerator.
    """

    mesh: object
    numerator: object
    volume: float
    prepared_integral: EqvPlastStrainIntegral | None = None
    comm: Intracomm | None = None
    refresh: Callable[[], None] | None = None  # local point refresh on every rank

    def __post_init__(self) -> None:
        if not np.isfinite(self.volume) or self.volume <= 0.0:
            raise ValueError(
                "mean_probe_eqv_plast_strain has an empty/nonfinite "
                "reference quadrature probe volume"
            )

    def evaluate(self, *, integrate: Callable[..., Any] | None) -> float:
        if self.prepared_integral is None:
            # Optional direct-caller integral path. The production driver
            # supplies the prepared reference-quadrature reader instead.
            if integrate is None:
                raise ValueError("PEEQ sampling needs an integral or an integration callback")
            if self.refresh is not None:
                self.refresh()
            num = float(integrate(self.numerator, self.mesh))
        elif self.comm is None:
            num = self.local_numerator()
        else:
            # A standalone observation (e.g. the initial row) still needs
            # only one SUM, including its failure bit. No consumer sees
            # placeholders.
            reduction_values = np.zeros(2)
            error = ""
            try:
                reduction_values[1] = self.local_numerator()
                if not np.isfinite(reduction_values[1]):
                    raise ValueError("non-finite PEEQ numerator")
            except Exception as exc:
                reduction_values[:] = (1.0, 0.0)
                error = f"rank {self.comm.rank}: {type(exc).__name__}: {exc}"
            failed, num = ds.reduce_sum(self.comm, reduction_values)
            if failed:
                errors = self.comm.allgather(error)
                ds.COMMUNICATION.mpi["allgather"] += 1
                raise RuntimeError("PEEQ observation: " + "; ".join(e for e in errors if e))
        return self.from_numerator(num)

    def local_numerator(self) -> float:
        if self.prepared_integral is None:
            raise RuntimeError("local PEEQ sampling requires the prepared reference integral")
        if self.refresh is not None:
            self.refresh()  # inside the callers' try blocks: a failure is the agreed one
        return float(self.prepared_integral.local_sum())

    def from_numerator(self, num: float) -> float:
        return _mean_eqv_plast_strain(num, self.volume)


class EnergyObservation(NamedTuple):
    """Mechanical energy quantities and work-balance totals, in joules."""

    kinetic_energy: float
    internal_work: float
    accounted_energy: float
    strain_energy: float
    plast_work: float
    friction_dissip: float
    viscous_dissip: float
    numerical_work: float
    total_from_internal_work: float


class ContactObservation(NamedTuple):
    """Last contact evaluation: area, pairs, depth, traction and energy."""

    algorithmic_contact_area: float
    active_pair_count: float
    max_penetration: float
    max_nominal_traction: float
    stored_contact_energy: float


class ProbeObservation(NamedTuple):
    """Sampled strain, displacement [m] and velocity [m/s]; no field reads.

    The strain average uses the configured reference cylinder. Projectile
    means use startup masses, including removed material; plate_max_disp_z
    is the signed plate-wide z-maximum, not the fixed point probe.
    """

    mean_probe_eqv_plast_strain: float
    projectile_mean_disp_z: float
    plate_probe_disp_z: float
    projectile_mean_vel_z: float
    projectile_mean_vel_x: float
    projectile_mean_disp_x: float
    plate_max_disp_z: float


@dataclass(frozen=True, slots=True)
class StartupMassWeights:
    """Startup lumped-mass weights for one component; not current mass."""

    dofs: np.ndarray
    weights: np.ndarray
    owned_weights: np.ndarray
    total: float

    @classmethod
    def build(
        cls,
        mass: npt.NDArray[np.float64],
        dofs: npt.NDArray[np.int64],
        owned: npt.NDArray[np.bool_] | None,
        comm: Intracomm | None,
    ) -> StartupMassWeights:
        # The denominator is this population's actual startup mass. A
        # dimensional floor changes its reported velocity/displacement
        # under a common mass scaling, even when every sum is
        # representable. Agree local admission before the SUM, including
        # empty MPI parts.
        with ds.collective_phase(comm, "projectile startup mass weights"):
            weights = np.asarray(mass)[dofs]
            # Integer-array indexing already snapshots mass; basic slices
            # need a copy.
            if not (type(dofs) is np.ndarray and dofs.ndim == 1 and dofs.dtype == np.int64):
                weights = weights.copy()
            if weights.ndim != 1 or not np.isfinite(weights).all() or np.any(weights < 0.0):
                raise ValueError("projectile weights must be finite nonnegative startup masses")
            if comm is not None:
                ownership = np.asarray(owned)
                if ownership.shape != np.shape(mass) or ownership.dtype.kind != "b":
                    raise ValueError("projectile startup mass needs matching DOF ownership")
                own = np.where(ownership[dofs], weights, 0.0)
            else:
                own = weights
            with np.errstate(over="ignore", invalid="ignore"):
                local_total = float(own.sum())
            if not np.isfinite(local_total):
                raise FloatingPointError("local projectile startup mass exceeds finite range")
        total = float(ds.reduce_sum(comm, local_total)) if comm is not None else local_total
        if not np.isfinite(total) or total <= 0.0:
            raise FloatingPointError("projectile startup mass must have a finite positive total")
        return cls(dofs, weights, own, total)


@dataclass(frozen=True, slots=True)
class ProjectileProbe:
    """Mass-weighted projectile-population kinematics using startup masses.

    With multiple instances these are aggregate means, not any one bullet's
    velocity/displacement. No rigid constraint connects their independent
    DOFs.

    Velocity is the live half-step vector and displacement the live
    integer-step vector. Startup mass weights stay fixed after relumping.
    MPI sums owned DOFs only and includes the empty master. No solution
    value is cached.
    """

    z: StartupMassWeights
    x: StartupMassWeights
    velocity: PhysicalVector
    displacement: PhysicalVector
    comm: Intracomm | None = None

    @classmethod
    def build(
        cls,
        mass: npt.NDArray[np.float64],
        indices: npt.NDArray[np.int64],
        n_vertices: int,
        velocity: PhysicalVector,
        displacement: PhysicalVector,
        *,
        owned: npt.NDArray[np.bool_] | None = None,
        comm: Intracomm | None = None,
    ) -> ProjectileProbe:
        array_indices = (
            type(n_vertices) is int
            and 0 <= n_vertices <= np.iinfo(np.int64).max // 3
            and type(indices) is np.ndarray
            and indices.ndim == 1
            and indices.dtype == np.int64
            and indices.min(initial=0) >= 0
            and indices.max(initial=-1) < n_vertices
        )
        # Bounded node IDs permit an exact int64 offset; other inputs keep
        # their coercions.
        zdofs = (
            indices + 2 * n_vertices
            if array_indices
            else np.array([n + 2 * n_vertices for n in indices], dtype=np.int64)
        )
        z_axis = StartupMassWeights.build(mass, zdofs, owned, comm)
        xdofs = indices.copy() if array_indices else np.array(list(indices), dtype=np.int64)
        x_axis = StartupMassWeights.build(mass, xdofs, owned, comm)
        return cls(z_axis, x_axis, velocity, displacement, comm)

    def _numerator(self, vector: ArrayVector | NumpyVec, axis: StartupMassWeights) -> float:
        weights = axis.owned_weights if self.comm is not None else axis.weights
        return float(np.dot(weights, as_array(vector)[axis.dofs]))

    def mean(self, vector: ArrayVector | NumpyVec, axis: StartupMassWeights) -> float:
        value = self._numerator(vector, axis)
        if self.comm is not None:
            value = ds.reduce_sum(self.comm, value)
        return value / axis.total

    def vz(self) -> float:
        return self.mean(self.velocity, self.z)

    def uz(self) -> float:
        return self.mean(self.displacement, self.z)

    def vx(self) -> float:
        return self.mean(self.velocity, self.x)

    def ux(self) -> float:
        return self.mean(self.displacement, self.x)

    def sample(self) -> tuple[float, float, float, float]:
        """Read (vz, uz, vx, ux) at one phase, with one MPI sum.

        Keep the scalar readers for isolated startup/debug observations. No
        field changes between these four reads, and all use startup masses.
        """
        parts = self.local_parts()
        if self.comm is not None:
            return self.from_parts(ds.reduce_sum(self.comm, np.asarray(parts)))
        return self.from_parts(parts)

    def local_parts(self) -> tuple[float, float, float, float]:
        """Return owned numerators at current fields for a SUM packet."""
        return (
            self._numerator(self.velocity, self.z),
            self._numerator(self.displacement, self.z),
            self._numerator(self.velocity, self.x),
            self._numerator(self.displacement, self.x),
        )

    def from_parts(
        self, totals: list[float] | tuple[float, ...] | npt.NDArray[np.float64]
    ) -> tuple[float, float, float, float]:
        """Normalize global numerator sums by frozen startup masses."""
        vz, uz, vx, ux = totals
        return (
            float(vz / self.z.total),
            float(uz / self.z.total),
            float(vx / self.x.total),
            float(ux / self.x.total),
        )


@dataclass(frozen=True, slots=True)
class DebugDiagnostics:
    """Optional read-only field instrumentation; readers include rank zero.

    The production non-finite guard belongs to
    fem.transactions.CellTransactions.
    """

    cfg: Config
    mass: NodalMass
    velocity: ArrayVector | NumpyVec
    displacement: NodalField
    indices: npt.NDArray[np.int64]
    reference: npt.NDArray[np.float64]
    n_vertices: int

    def sum(self, value: npt.NDArray[np.float64] | float) -> float:
        return ds.reduce_sum(self.mass.comm, float(value))

    def initial_stress(self, history: GpState) -> None:
        if self.cfg.debug.debug_norms:
            print(
                "DEBUG After first update_plasticity: s11_gp "
                f"max={local_abs_max(as_array(history.s11.vec))}, s22_gp "
                f"max={local_abs_max(as_array(history.s22.vec))}"
            )

    def initial_norms(self) -> dict[str, float] | None:
        if self.cfg.debug.debug_norms:
            _v_check = as_array(self.velocity)
            _ke_total = 0.5 * ds.owned_sum(
                self.mass.comm, self.mass.array * (_v_check * _v_check), self.mass.owned
            )
            _vz_max = ds.reduce_max(
                self.mass.comm,
                float(
                    np.max(np.abs(_v_check[2 * self.n_vertices : 3 * self.n_vertices]), initial=0.0)
                ),
            )
            _u_norm = ds.vector_norm(self.mass.comm, self.displacement.vec, self.mass.owned)
            _m_min = ds.reduce_min(
                self.mass.comm, float(np.min(self.mass.array[self.mass.array > 0], initial=np.inf))
            )
            _m_max = ds.reduce_max(self.mass.comm, float(np.max(self.mass.array, initial=0.0)))
            if self.mass.comm is None:
                _nb_global = len(self.indices)
            else:
                owned = self.mass.owned
                # Fail together if any rank lacks an ownership mask.
                count = np.nan if owned is None else float(np.count_nonzero(owned[self.indices]))
                total = self.sum(count)
                if not np.isfinite(total):
                    raise ValueError("distributed node counts require a mass ownership mask")
                _nb_global = int(total)
            print(
                f"DEBUG Init: KE_total={_ke_total:.6e}, vz_max={_vz_max:.1f}, ||u||={_u_norm:.6e}"
            )
            print(f"DEBUG Init: mlump min={_m_min:.6e}, max={_m_max:.6e}")
            print(f"DEBUG Init: bullet nodes={_nb_global}")
            for _bn in self.indices[:5]:
                print(
                    f"  bullet node {_bn}: ref_pos=({self.reference[_bn, 0]:.6f}, "
                    f"{self.reference[_bn, 1]:.6f}, {self.reference[_bn, 2]:.6f}), "
                    f"vz={_v_check[_bn + 2 * self.n_vertices]:.1f}"
                )
            return dict(
                kinetic=_ke_total,
                vz_max=_vz_max,
                displacement=_u_norm,
                mass_min=_m_min,
                mass_max=_m_max,
                bullet_nodes=_nb_global,
            )
        return None

    def initial_kinetic(
        self, ke_plate: float, ke_bullet: float, projectile: ProjectileProbe
    ) -> None:
        if self.cfg.debug.debug_norms:
            print(
                f"DEBUG Init: ke_plate={ke_plate:.6e}, ke_bullet={ke_bullet:.6e}, "
                f"projectile_mean_vel_z={projectile.vz():.1f}"
            )

    def force_norms(
        self, step: int, internal: ArrayVector, contact: ArrayVector, contact_diag: dict
    ) -> None:
        if self.cfg.debug.debug_norms and (
            step < 50
            or step % 100 == 0
            or (step >= 80 and step <= 100)
            or (step >= 140 and step <= 220 and (step % 5 == 0))
        ):
            _f_int_norm = ds.vector_norm(self.mass.comm, internal, self.mass.owned)
            _f_cont_norm = ds.vector_norm(self.mass.comm, contact, self.mass.owned)
            _n_cap = contact_diag.get("n_trac_capped", 0)
            _n_warn = contact_diag.get("n_pen_warn", 0)
            print(
                f"  DEBUG step {step}: ||f_int||={_f_int_norm:.6e}, "
                f"||f_contact||={_f_cont_norm:.6e}, n_active={contact_diag['n_active']}, "
                f"pen_max={contact_diag['pen_max']:.6e}, "
                f"tmax={contact_diag.get('tmax', 0.0):.6e}, capped={_n_cap}, "
                f"penwarn={_n_warn}"
            )

    def pre_constitutive(self, step: int, measures: ElementMeasures) -> None:
        if self.cfg.debug.debug_norms and 85 <= step <= 100:
            _u_nan = not np.all(np.isfinite(as_array(self.displacement.vec)))
            _v_nan = not np.all(np.isfinite(as_array(self.velocity)))
            _minJ_pre = measures.minimum(step=step + 1)
            print(f"  PRE-CONST step {step}: u_nan={_u_nan}, v_nan={_v_nan}, minJ={_minJ_pre:.6e}")
            if _u_nan or _v_nan:
                _u_arr_chk = as_array(self.displacement.vec)
                _v_arr_chk = as_array(self.velocity)
                if _u_nan:
                    _bad_u = np.where(~np.isfinite(_u_arr_chk))[0]
                    print(f"    u NaN DOFs: {_bad_u[:10]}")
                if _v_nan:
                    _bad_v = np.where(~np.isfinite(_v_arr_chk))[0]
                    print(f"    v NaN DOFs: {_bad_v[:10]}")


def _velocity_array(velocity: _Velocity) -> npt.NDArray[np.float64]:
    return velocity if isinstance(velocity, np.ndarray) else as_array(velocity)


def ke_bullet(
    mlump_arr: npt.NDArray[np.float64],
    vel_half: _Velocity,
    bullet_node_indices: npt.NDArray[np.int64],
    n_verts: int,
    owned: npt.NDArray[np.bool_] | None = None,
) -> float:
    """Kinetic energy of the bullet region via lumped mass.

    `owned` : a per-dof bool mask of the dofs this rank owns; the sum runs
    over those and the caller allreduces. None -- the serial run
    -- includes every component. Terms retain their product order; the
    reduction may reassociate their floating-point sum. Projectile node
    indices describe a region: they must be distinct and in [0, n_verts).
    """
    return _bullet_kinetic(
        mlump_arr, _velocity_array(vel_half), bullet_node_indices, n_verts, owned
    )[0]


def _bullet_kinetic(
    mlump_arr: npt.NDArray[np.float64],
    v_arr: npt.NDArray[np.float64],
    bullet_node_indices: npt.NDArray[np.int64],
    n_verts: int,
    owned: npt.NDArray[np.bool_] | None,
) -> tuple[float, npt.NDArray[np.int64]]:
    """Return projectile kinetic energy and its owned DOFs."""
    nodes = np.asarray(
        bullet_node_indices
        if isinstance(bullet_node_indices, np.ndarray)
        else list(bullet_node_indices),
        dtype=np.int64,
    )
    if nodes.ndim != 1 or np.any(nodes < 0) or np.any(nodes >= n_verts):
        raise ValueError("projectile kinetic energy needs in-range node indices")
    if nodes.size > 1 and not np.all(nodes[1:] > nodes[:-1]):
        if np.unique(nodes).size != nodes.size:
            raise ValueError("projectile kinetic energy needs distinct node indices")
    dofs = (nodes[:, None] + np.arange(3) * n_verts).reshape(-1)
    if owned is not None:
        dofs = dofs[owned[dofs]]
    velocity = v_arr[dofs]
    terms = np.empty(len(dofs) + 1, dtype=float)
    terms[0] = 0.0
    # Preserve (m*v)*v, distinct from the total energy's m*(v*v).
    np.multiply(mlump_arr[dofs], velocity, out=terms[1:])
    terms[1:] *= velocity
    return 0.5 * float(np.sum(terms)), dofs


def ke_plate(
    mlump_arr: npt.NDArray[np.float64],
    vel_half: _Velocity,
    bullet_node_indices: npt.NDArray[np.int64],
    n_verts: int,
    owned: npt.NDArray[np.bool_] | None = None,
) -> float:
    """Owned kinetic energy outside the projectile; see ke_regions."""
    return ke_regions(mlump_arr, vel_half, bullet_node_indices, n_verts, owned)[0]


def ke_regions(
    mlump_arr: npt.NDArray[np.float64],
    vel_half: _Velocity,
    bullet_node_indices: npt.NDArray[np.int64],
    n_verts: int,
    owned: npt.NDArray[np.bool_] | None = None,
) -> tuple[float, float]:
    """Owned (plate, projectile) energies from the live half-step velocity.

    Sum plate terms directly: subtracting a large projectile energy from
    the total loses the quiet plate's significant digits. Retain the
    total-energy range check and both product definitions, m*(v*v) for
    plate and (m*v)*v for projectile. Nonfinite totals retain the original
    subtraction result so partitioning cannot hide an invalid total. MPI
    reductions remain the caller's; neither live masses nor
    region/ownership indices are cached.
    """
    v = _velocity_array(vel_half)
    values = v * v
    np.multiply(mlump_arr, values, out=values)
    if owned is not None:
        # Products still evaluate before masking, retaining explicit FP
        # traps. This fresh array can discard ghosts once instead of
        # gathering owners for each sum; no live mass/velocity storage is
        # modified.
        values[~owned] = 0.0
    total = 0.5 * float(values.sum())
    bullet, dofs = _bullet_kinetic(mlump_arr, v, bullet_node_indices, n_verts, owned)
    if not np.isfinite(total) or not np.isfinite(bullet):
        return total - bullet, bullet
    values[dofs] = 0.0
    plate = 0.5 * float(values.sum())
    return plate, bullet


def orphan_mass(
    mlump_arr: npt.NDArray[np.float64],
    physical: npt.NDArray[np.float64],
    owned: npt.NDArray[np.bool_] | None = None,
) -> npt.NDArray[np.float64]:
    """Return the numerical mass of owned orphan dofs, zero elsewhere."""
    owned = np.ones_like(mlump_arr, dtype=bool) if owned is None else owned
    return np.where((physical == 0.0) & owned, mlump_arr, 0.0)


def orphan_kinetic(om: npt.NDArray[np.float64], velocity: npt.NDArray[np.float64]) -> float:
    """Return 1/2 sum om v^2, the orphan dofs' share of kinetic_energy.

    Local owned-DOF contribution; the reduction is the caller's.
    """
    return 0.5 * np.sum(om * velocity * velocity)


def physical_kinetic(
    physical: npt.NDArray[np.float64],
    velocity: npt.NDArray[np.float64],
    owned: npt.NDArray[np.bool_] | None = None,
) -> float:
    """Return 1/2 sum m_physical v^2 over owned dofs (existing material).

    Local contribution; the caller performs the reduction.
    """
    m = physical if owned is None else np.where(owned, physical, 0.0)
    return 0.5 * np.sum(m * velocity * velocity)


# -------------------------------------------------------------------------
# displacement probes
# -------------------------------------------------------------------------
def plate_max_disp_z(u_h: NodalField, plate_zdofs: npt.NDArray[np.int64]) -> float:
    """Return the local plate z-maximum, -inf for an empty part."""
    if plate_zdofs.size == 0:
        return -np.inf
    values = as_array(u_h.vec)[plate_zdofs]
    if not np.isfinite(values).all():
        raise ValueError("non-finite plate displacement")
    return float(np.max(values))


def mean_probe_eqv_plast_strain(
    mesh: GmshMesh,
    eqp_gp: npt.NDArray[np.float64],
    probe_mask: npt.NDArray[np.bool_],
    irs_dx: Any,
    *,
    integrate: Callable[..., Any],
    coefficient_function: Callable[..., Any],
) -> float:
    """Return the equivalent-plastic-strain average on the probe mask.

    For the standard plate probe, the caller supplies the cylinder at
    (geometry.probe_x0, geometry.probe_y0), sized by probe_r and probe_z.
    The integration callback and volume measure determine the weighting.

    Both failure modes raise. An empty probe volume would make the average
    a 0/0 that quietly becomes whatever the division produces, and a
    negative average is impossible for an equivalent plastic strain
    -- neither should reach the monitor as a number.
    """
    eqp_cf = coefficient_function(eqp_gp)
    den = float(integrate(probe_mask * irs_dx, mesh))
    if not np.isfinite(den) or den <= 0.0:
        raise RuntimeError(
            f"mean_probe_eqv_plast_strain has an empty/non-finite plate probe volume: {den!r}"
        )
    num = float(integrate(eqp_cf * probe_mask * irs_dx, mesh))
    return _mean_eqv_plast_strain(num, den)


# -------------------------------------------------------------------------
# contact and energy summaries
# -------------------------------------------------------------------------
def contact_diagnostics(last_diag: dict[str, float]) -> tuple[float, ...]:
    """Unpack the last node-to-segment contact evaluation.

    Returns (contact_area, contact_engaged, pen_max, tmax,
    stored_contact_energy). `contact_engaged` is the COUNT of active pairs
    (forward + reverse), not a boolean -- a boolean would hide the
    difference between one pair and sixty.
    """
    return (
        last_diag["contact_area"],
        float(last_diag["n_active"]),
        last_diag["pen_max"],
        last_diag["tmax"],
        last_diag["stored_contact_energy"],
    )


def energy_diagnostics(
    strain_energy: float,
    internal_work: float,
    plast_work: float,
    damage_dissip: float,
    friction_dissip: float,
    bulk_viscous_work: float,
    contact_damping_work: float,
    numerical_work: float,
    removed_internal: float,
    removed_kinetic: float,
    plate_kinetic_energy: float,
    projectile_kinetic_energy: float,
    work_split_residual: float = 0.0,
    thermal_exchange: float = 0.0,
    material_hg_work_corr: float = 0.0,
    removed_contact: float = 0.0,
) -> tuple[float, ...]:
    """Assemble monitor energy quantities without accumulating work.

    All arguments are in joules. Returns nine values in EnergyObservation
    field order. accounted_energy includes the work-split residual and
    therefore reconstructs the internal-work balance. Independent checks
    are needed to validate its individual terms; see docs/imppy/output.md
    for time levels.

    strain_energy is the current recoverable-energy diagnostic, including
    degradation when damage is enabled. internal_work is accumulated stress
    work (internal_work). plast_work is the constitutive work of degraded
    stress (plast_work), excluding removed-cell work. It must not be
    replaced by internal_work_remainder, which closes against internal work
    by construction and cannot validate the plastic return map.

    damage_dissip is the recoverable energy released by damage, sum(w Y
    dD). work_split_residual is internal_work_remainder minus plast_work,
    damage_dissip, removed_internal and thermal_exchange, with the
    material-hourglass correction also subtracted by the caller. It
    includes work quadrature error and hypoelastic energy non-conjugacy,
    and enters accounted_energy separately. numerical_work is signed
    algorithmic/control work; friction_dissip, bulk_viscous_work and
    contact_damping_work retain their separate accounts.

    removed_internal includes recoverable energy and signed last-interval
    work of removed elements; its contribution cancels against its part of
    the residual. removed_kinetic is energy lost with removed mass.
    Regional kinetic energies use the live half-step velocity.
    thermal_exchange is the Level-2 thermal energy change beyond heat
    already included in plastic/damage dissipation.

    material_hg_work_corr is published-minus-point work, -1/2 V0 J a
    (R_pub,n + R_pub,n+1) · eta. The caller subtracts it from the residual;
    this function adds it to accounted_energy. It is zero in other modes.
    removed_contact is contact storage released by deletion and transferred
    out of numerical_work; it is added to both totals. Its zero case
    retains the existing arithmetic without an additional addition.
    """
    kinetic_energy = plate_kinetic_energy + projectile_kinetic_energy
    # viscous_dissip combines bulk viscosity with contact damping.
    viscous_dissip = bulk_viscous_work + contact_damping_work
    # Internal work includes bulk-viscous force work and the work later
    # assigned to removed internal energy. Add friction, contact damping
    # and removed kinetic energy separately.
    total_from_internal_work = (
        kinetic_energy
        + internal_work
        + numerical_work
        + friction_dissip
        + contact_damping_work
        + removed_kinetic
    )
    # The residual closes the internal-work identity while the constitutive
    # terms remain visible. Keep negative plast_work visible; do not clamp
    # it.
    accounted_energy = (
        kinetic_energy
        + strain_energy
        + plast_work
        + damage_dissip
        + work_split_residual
        + removed_internal
        + removed_kinetic
        + friction_dissip
        + viscous_dissip
        + numerical_work
        + thermal_exchange
    )
    if material_hg_work_corr:
        accounted_energy = (
            accounted_energy + material_hg_work_corr
        )  # applied only for material hourglass
    if removed_contact:  # no work when no contact-storage removal was booked
        accounted_energy = accounted_energy + removed_contact
        total_from_internal_work = total_from_internal_work + removed_contact
    return (
        kinetic_energy,
        internal_work,
        accounted_energy,
        strain_energy,
        plast_work,
        friction_dissip,
        viscous_dissip,
        numerical_work,
        total_from_internal_work,
    )


def local_max(a: npt.NDArray[np.float64]) -> float:
    """Return a per-point array's max, 0.0 if the rank has no points."""
    a = np.asarray(a)
    return float(np.max(a)) if a.size else 0.0


def local_abs_max(a: npt.ArrayLike) -> float:
    a = np.asarray(a)
    return float(np.max(np.abs(a))) if a.size else 0.0
