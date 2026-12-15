"""Serial rigid-projectile projection, velocity-level contact constraints.

The driver orders velocity projection, KIN, DC and drift explicitly.
Geometry and diagnostics belong to this runtime; configuration remains in
Config. A rejected KIN solve can leave trial velocities and diagnostic
flags modified. The enclosing solver owns full-step rollback or terminal
invalidation.
"""

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.spatial import ConvexHull

from imppy.fem.fields import as_array
from imppy.regncontrol.pgs import pgs_row_ok

if TYPE_CHECKING:
    from imppy.config import Config
    from imppy.constitutive.energy import EnergyTransfers
    from imppy.fem.fields import NodalField
    from imppy.fem.mass import NodalMass
    from imppy.reporting.runtime import MomentumAccount


# Lower and upper bounds in that order, including zero-dimensional sums.
_Interval = tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]


def admitted_inertia(
    inertia: npt.NDArray[np.float64], conditioning: float
) -> npt.NDArray[np.float64] | None:
    """Return the symmetric inertia only if SPD and well conditioned."""
    if inertia.shape != (3, 3):
        return None
    symmetric = 0.5 * (inertia + inertia.T)
    if not np.all(np.isfinite(symmetric)):
        return None
    scale = float(np.max(np.abs(symmetric)))
    if scale <= 0.0 or np.max(np.abs(inertia - symmetric)) > 1e-9 * scale:
        return None
    try:
        eigenvalues = np.linalg.eigvalsh(symmetric)
        if not (
            np.all(np.isfinite(eigenvalues))
            and eigenvalues[-1] > 0.0
            and eigenvalues[0] > conditioning * eigenvalues[-1]
        ):
            return None
        np.linalg.cholesky(symmetric)
    except np.linalg.LinAlgError:
        return None
    return symmetric


def _cross_matrix(vector: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _curvature_add(a: _Interval, b: _Interval) -> _Interval:
    az, bz = (a[0] == 0.0) & (a[1] == 0.0), (b[0] == 0.0) & (b[1] == 0.0)
    return (
        np.where(az, b[0], np.where(bz, a[0], np.nextafter(a[0] + b[0], -math.inf))),
        np.where(az, b[1], np.where(bz, a[1], np.nextafter(a[1] + b[1], math.inf))),
    )


def _curvature_multiply(a: _Interval, b: _Interval | tuple[float, float]) -> _Interval:
    values = np.array((a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]))
    zero = ((a[0] == 0.0) & (a[1] == 0.0)) | ((b[0] == 0.0) & (b[1] == 0.0))
    return (
        np.where(zero, 0.0, np.nextafter(values.min(axis=0), -math.inf)),
        np.where(zero, 0.0, np.nextafter(values.max(axis=0), math.inf)),
    )


def _curvature_sum(a: _Interval) -> _Interval:
    """Reduce outward; gamma_n also covers NumPy's possible sum order."""
    n_eps = len(a[0]) * np.finfo(float).eps
    if n_eps >= 0.125:
        raise ValueError("rigid force curvature reduction budget exceeded")
    gamma = math.nextafter(n_eps / (1.0 - n_eps), math.inf)
    denominator = math.nextafter(1.0 - gamma, -math.inf)
    results = []
    for values, direction in zip(a, (-1.0, 1.0)):
        total = np.sum(values, axis=0)
        absolute = np.sum(np.abs(values), axis=0)
        error = np.nextafter(gamma * np.nextafter(absolute / denominator, math.inf), math.inf)
        results.append(
            np.where(
                absolute == 0.0, 0.0, np.nextafter(total + direction * error, direction * math.inf)
            )
        )
    return results[0], results[1]


def _curvature_scale(a: _Interval, exponent: int) -> _Interval:
    """Power-of-two interval scaling, including subnormal rounding."""
    out = []
    for values, direction in zip(a, (-math.inf, math.inf)):
        scaled = np.ldexp(values, exponent)
        if not np.all(np.isfinite(scaled)):
            raise ValueError("nonfinite rigid force curvature scaling")
        exact = np.ldexp(scaled, -exponent) == values
        out.append(np.where(exact, scaled, np.nextafter(scaled, direction)))
    return out[0], out[1]


def _curvature_matrix_product(a: _Interval, b: _Interval) -> _Interval:
    result: _Interval = (np.zeros((3, 3)), np.zeros((3, 3)))
    for j in range(3):
        result = _curvature_add(
            result,
            _curvature_multiply(
                (a[0][:, j : j + 1], a[1][:, j : j + 1]), (b[0][j : j + 1, :], b[1][j : j + 1, :])
            ),
        )
    return result


def _curvature_rows(a: _Interval, *, signed_diagonal: bool = False) -> float:
    if not np.all(np.isfinite(a)) or np.any(a[0] > a[1]):
        raise ValueError("nonfinite rigid force curvature matrix enclosure")
    absolute = np.maximum(np.abs(a[0]), np.abs(a[1]))
    if signed_diagonal:
        absolute = absolute.copy()
        np.fill_diagonal(absolute, np.diag(a[1]))
    return float(np.max(_curvature_sum((absolute.T, absolute.T))[1]))


def _torque_free_rotation(
    inertia: npt.NDArray[np.float64],
    momentum: npt.ArrayLike,
    dt: float,
    conditioning: float,
    *,
    path: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Body midpoint/Cayley kinetic subflow, staged and bounded in work.

    R maps body to space and advances as R_new=R_old*Q. Midpoint Euler
    gives l_new=Q.T*l_old, preserving spatial angular momentum and
    rotational energy. Each internal interval has |h|*|L|/I_min<=1/2: every
    midpoint solution lies in |l_mid|<=|L|, and this bound makes the
    quadratic map's Lipschitz constant at most 1/2 there. Thus a converged
    root is the branch continuous from h=0. The numerical method rejects
    the full drift if it needs more than 64 intervals or Newton fails.
    """
    admitted = admitted_inertia(inertia, conditioning)
    momentum = np.asarray(momentum, dtype=float)
    if (
        admitted is None
        or momentum.shape != (3,)
        or not np.all(np.isfinite(momentum))
        or not math.isfinite(dt)
    ):
        raise np.linalg.LinAlgError("invalid torque-free inertia, momentum or increment")
    magnitude = float(np.max(np.abs(momentum)))
    if magnitude == 0.0 or dt == 0.0:
        return np.eye(3), momentum.copy()
    scale = float(np.max(np.abs(admitted)))
    normalized = admitted / scale
    inverse = np.linalg.solve(normalized, np.eye(3))
    smallest = float(np.linalg.eigvalsh(normalized)[0])
    ell = momentum / magnitude
    # Evaluate dt*|L|/I_scale without overflowing an avoidable
    # intermediate.
    mt, et = math.frexp(float(dt))
    ml, el = math.frexp(magnitude)
    mi, ei = math.frexp(scale)
    try:
        time_momentum = math.ldexp(mt * ml / mi, et + el - ei)
    except OverflowError as exc:
        raise np.linalg.LinAlgError("torque-free subdivision budget exceeded") from exc
    ratio = abs(time_momentum) * float(np.linalg.norm(ell)) / smallest
    if not math.isfinite(ratio) or ratio > 32.0:
        raise np.linalg.LinAlgError("torque-free subdivision budget exceeded")
    intervals = max(1, math.ceil(2.0 * ratio))
    alpha = 0.5 * time_momentum / intervals
    rotation = np.eye(3)
    identity = np.eye(3)
    tolerance = 8.0 * np.finfo(float).eps * max(float(np.linalg.norm(ell)), 1.0)
    for _ in range(intervals):
        start = ell.copy()
        midpoint = start.copy()
        for _iteration in range(24):
            omega = inverse @ midpoint
            residual = midpoint - start - alpha * np.cross(midpoint, omega)
            norm = float(np.max(np.abs(residual)))
            if math.isfinite(norm) and norm <= tolerance:
                break
            jacobian = (
                identity + alpha * _cross_matrix(omega) - alpha * _cross_matrix(midpoint) @ inverse
            )
            delta = np.linalg.solve(jacobian, residual)
            accepted = False
            for backtrack in range(8):
                candidate = midpoint - math.ldexp(1.0, -backtrack) * delta
                trial = candidate - start - alpha * np.cross(candidate, inverse @ candidate)
                trial_norm = float(np.max(np.abs(trial)))
                if math.isfinite(trial_norm) and trial_norm < norm:
                    midpoint = candidate
                    accepted = True
                    break
            if not accepted:
                raise np.linalg.LinAlgError("torque-free midpoint Newton stagnated")
        else:
            raise np.linalg.LinAlgError("torque-free midpoint Newton budget exceeded")
        spin = alpha * _cross_matrix(inverse @ midpoint)
        increment = np.linalg.solve(identity - spin, identity + spin)
        if path is not None:
            path.append((rotation.copy(), spin.copy()))
        rotation = rotation @ increment
        # This transport enforces the spatial momentum map; its agreement
        # with 2*l_mid-l_old is the solved midpoint equation, not a KE
        # rescale.
        ell = increment.T @ start
    if not (np.all(np.isfinite(rotation)) and np.all(np.isfinite(ell))):
        raise np.linalg.LinAlgError("nonfinite torque-free drift")
    return rotation, magnitude * ell


@dataclass(slots=True)
class RigidConstraintState:
    """Rigid-constraint geometry, pending work and projection accounts.

    Physical rigid kinematics are derived from nodal fields in
    ``RigidFrame``.
    """

    pose: dict = field(
        default_factory=lambda: {
            "max_position_correction": 0.0,
            "projection_events": 0,
            "ke_gain": 0.0,
        }
    )
    kin: dict = field(
        default_factory=lambda: {"n_rows_max": 0, "lam_max": 0.0, "KEinj_kc": 0.0, "sweeps_max": 0}
    )
    dissipation: float = 0.0
    hull: list = field(default_factory=lambda: [None])
    planes: list = field(default_factory=lambda: [None])
    cross_term: list = field(default_factory=lambda: [None])


@dataclass(frozen=True, slots=True)
class RigidFrame:
    center: npt.NDArray[np.float64]
    velocity: npt.NDArray[np.float64]
    omega: npt.NDArray[np.float64]
    inertia: npt.NDArray[np.float64]
    rx: npt.NDArray[np.float64]
    ry: npt.NDArray[np.float64]
    rz: npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class RigidRuntime:
    """Fixed-mass rigid pose/velocity constraints for a serial projectile.

    Construction is disabled for a deformable projectile and rejects MPI.
    The driver orders velocity projection, contact correction and pose
    drift. Projection methods operate on trial fields; their
    return/diagnostic state must be checked before accepting the step or
    sampling physical results.
    """

    cfg: "Config"
    nodal_mass: "NodalMass"
    displacement: "NodalField"
    indices: npt.NDArray[np.int64]
    masses: npt.NDArray[np.float64]
    mass: float
    reference: npt.NDArray[np.float64]
    relative: npt.NDArray[np.float64]
    plate_indices: npt.NDArray[np.int64]
    plate_reference: npt.NDArray[np.float64]
    n_vertices: int
    contact_length: float
    handover_depth: float
    energy_transfers: "EnergyTransfers"
    state: RigidConstraintState
    pgs_fail: list[str | None]
    pgs_forensic: list[tuple[str, str, str] | None]

    @classmethod
    def build(
        cls,
        cfg: "Config",
        *,
        nodal_mass: "NodalMass",
        displacement: "NodalField",
        indices: npt.NDArray[np.int64],
        reference: npt.NDArray[np.float64],
        plate_indices: npt.NDArray[np.int64],
        plate_reference: npt.NDArray[np.float64],
        n_vertices: int,
        contact_length: float,
        handover_depth: float,
        energy_transfers: "EnergyTransfers",
        state: "RigidConstraintState",
        pgs_fail: list[str | None],
        pgs_forensic: list[tuple[str, str, str] | None],
    ) -> "RigidRuntime | None":
        if not cfg.scenario.rigid_bullet:
            return None
        if cfg.parallel.use_mpi:
            raise RuntimeError("rigid-body/KIN runtime requires serial execution")
        indices = np.array(list(indices), dtype=np.int64)
        bullet_dofs = indices[:, None] + n_vertices * np.arange(3)
        inverse = nodal_mass.inverse[bullet_dofs]
        if not np.all(np.isfinite(inverse) & (inverse > 0.0)):
            raise ValueError(
                "rigid projection requires unconstrained projectile DOFs with positive inverse mass"
            )
        masses = nodal_mass.array[indices].copy()
        if not masses.size or not np.all(np.isfinite(masses) & (masses > 0.0)):
            raise ValueError("rigid projection requires nonempty finite positive nodal mass")
        with np.errstate(over="ignore", invalid="ignore"):
            mass = float(masses.sum())
        if not math.isfinite(mass) or mass <= 0.0:
            raise ValueError("rigid projection requires finite positive total mass")
        reference = np.array([reference[n] for n in indices], dtype=float).reshape(-1, 3)
        center = np.sum(masses[:, None] * reference, axis=0) / mass
        return cls(
            cfg,
            nodal_mass,
            displacement,
            indices,
            masses,
            mass,
            reference,
            reference - center,
            plate_indices,
            plate_reference,
            n_vertices,
            contact_length,
            handover_depth,
            energy_transfers,
            state,
            pgs_fail,
            pgs_forensic,
        )

    def force_curvature_bound(
        self, *channels: tuple[npt.NDArray[np.float64] | None, float]
    ) -> float:
        """Positive mass-scaled curvature of the rigid embedding, in s^-2.

        Each channel is (component-blocked nodal force, sign), with sign
        +/-1; None arrays are inactive. Only this body's nodes are
        gathered. No force, history, energy transfers or diagnostic state
        is modified.

        For x_i=c+R a_i, G_i=[I,-[r_i]x], G.T M G=diag(M,I_body). An
        ambient symmetric force comparison H<=Lambda*M therefore supplies
        G.T H G<=Lambda*M_rigid, but the curved rigid embedding also
        contributes S=sum((r_i.f_i)I-sym(r_i f_i.T)) to the rotational
        potential Hessian. The same S is the symmetric geometric term for a
        general applied force's instantaneous Jacobian. This returns a
        positive upper bound on I^-1/2 S I^-1/2, to ADD to the ambient
        comparison. It does not bound future branch changes, gyroscopic
        dynamics or a nonlinear trajectory.

        Signed intervals form physical inertia and S. A numerical Cholesky
        whitening is only a candidate: the interval residual W*I*W.T-I must
        have norm<1. Gershgorin on W*S*W.T divided by that certified margin
        then proves the bound without trusting numerical eigenvalues. Power
        scaling avoids avoidable products outside the floating-point range;
        unresolved/nonfinite evidence refuses instead of adding a mass
        floor.
        """
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            indices, nv = self.indices, self.n_vertices
            u = as_array(self.displacement.vec)
            positions = self.reference + np.column_stack([u[indices + j * nv] for j in range(3)])
            if not np.all(np.isfinite(positions)):
                raise ValueError("nonfinite rigid force curvature geometry")
            force: _Interval = (np.zeros_like(positions), np.zeros_like(positions))
            for array, sign in channels:
                if sign not in (-1.0, 1.0):
                    raise ValueError("rigid force curvature channel sign must be +/-1")
                if array is None:
                    continue
                array = np.asarray(array)
                if array.shape != (3 * nv,) or array.dtype.kind != "f" or array.dtype.itemsize > 8:
                    raise ValueError(
                        "rigid force curvature needs component-blocked floating force channels"
                    )
                values = np.column_stack([array[indices + j * nv] for j in range(3)]).astype(
                    float, copy=False
                )
                if not np.all(np.isfinite(values)):
                    raise ValueError("nonfinite rigid force curvature force")
                values = values if sign == 1.0 else -values
                force = _curvature_add(force, (values, values))
            if all(np.all(v == 0.0) for v in force):
                return 0.0
            magnitude = max(float(np.max(np.abs(v))) for v in force)
            if magnitude == 0.0:
                return 0.0
            ef = math.frexp(magnitude)[1]
            force = _curvature_scale(force, -ef)
            # Local origin avoids a common translation entering the
            # inertia.
            local = _curvature_add((positions, positions), (-positions[0], -positions[0]))
            radius = max(float(np.max(np.abs(v))) for v in local)
            if not math.isfinite(radius) or radius <= 0.0:
                raise ValueError("degenerate rigid force curvature geometry")
            er = math.frexp(radius)[1]
            local = _curvature_scale(local, -er)
            em = math.frexp(float(np.max(self.masses)))[1]
            mass = _curvature_scale((self.masses, self.masses), -em)
            total = _curvature_sum(mass)
            if not float(total[0]) > 0.0:
                raise ValueError("unresolved rigid force curvature mass")
            inverse = (
                math.nextafter(1.0 / float(total[1]), -math.inf),
                math.nextafter(1.0 / float(total[0]), math.inf),
            )
            weighted = _curvature_multiply((mass[0][:, None], mass[1][:, None]), local)
            center = _curvature_multiply(_curvature_sum(weighted), inverse)
            r = _curvature_add(local, (-center[1], -center[0]))
            # Include the actual projection's rounded COM/radii as well as
            # the physical mass-centred values. A poorly resolved common
            # translation must widen/refuse the certificate, not disappear
            # because this calculation used a more accurate local origin.
            projection_center = np.sum(self.masses[:, None] * positions, axis=0) / self.mass
            projection_r = _curvature_scale(
                (positions - projection_center, positions - projection_center), -er
            )
            r = (np.minimum(r[0], projection_r[0]), np.maximum(r[1], projection_r[1]))
            inertia = (np.empty((3, 3)), np.empty((3, 3)))
            stress = (np.empty((3, 3)), np.empty((3, 3)))
            for j in range(3):
                for k in range(j, 3):
                    if j == k:
                        ii: _Interval = (np.zeros(len(indices)), np.zeros(len(indices)))
                        ss: _Interval = (np.zeros(len(indices)), np.zeros(len(indices)))
                        for axis in range(3):
                            if axis == j:
                                continue
                            a = (r[0][:, axis], r[1][:, axis])
                            ii = _curvature_add(ii, _curvature_multiply(a, a))
                            ss = _curvature_add(
                                ss, _curvature_multiply(a, (force[0][:, axis], force[1][:, axis]))
                            )
                    else:
                        ii = _curvature_multiply((r[0][:, j], r[1][:, j]), (r[0][:, k], r[1][:, k]))
                        ii = (-ii[1], -ii[0])
                        ss = _curvature_add(
                            _curvature_multiply(
                                (r[0][:, j], r[1][:, j]), (force[0][:, k], force[1][:, k])
                            ),
                            _curvature_multiply(
                                (r[0][:, k], r[1][:, k]), (force[0][:, j], force[1][:, j])
                            ),
                        )
                        ss = (-0.5 * ss[1], -0.5 * ss[0])
                    ii = _curvature_sum(_curvature_multiply(ii, mass))
                    ss = _curvature_sum(ss)
                    for side in range(2):
                        inertia[side][j, k] = inertia[side][k, j] = ii[side]
                        stress[side][j, k] = stress[side][k, j] = ss[side]
            middle = 0.5 * inertia[0] + 0.5 * inertia[1]
            if admitted_inertia(middle, self.cfg.solvers.pgs_i_cond_rel) is None:
                raise ValueError("nonregular rigid force curvature inertia")
            try:
                W = np.linalg.solve(np.linalg.cholesky(middle), np.eye(3))
            except np.linalg.LinAlgError as error:
                raise ValueError("nonregular rigid force curvature whitening") from error

            def whiten(a: _Interval) -> _Interval:
                return _curvature_matrix_product(_curvature_matrix_product((W, W), a), (W.T, W.T))

            unit = whiten(inertia)
            residual = _curvature_add(unit, (-np.eye(3), -np.eye(3)))
            eta = _curvature_rows(residual)
            if not math.isfinite(eta) or eta >= 1.0:
                raise ValueError("unresolved rigid force curvature inertia residual")
            upper = max(0.0, _curvature_rows(whiten(stress), signed_diagonal=True))
            margin = math.nextafter(1.0 - eta, -math.inf)
            value = math.nextafter(upper / margin, math.inf) if upper else 0.0
            try:
                value = math.ldexp(value, ef - em - er)
            except OverflowError as error:
                raise ValueError("nonfinite rigid force curvature bound") from error
            if not math.isfinite(value):
                raise ValueError("nonfinite rigid force curvature bound")
            return math.nextafter(value, math.inf) if upper else 0.0

    def _record_failure(self, code: str, detail: str) -> None:
        """Publish the failure marker and its explanation together."""
        self.pgs_fail[0] = "KIN"
        self.pgs_forensic[0] = ("KIN", code, detail)

    def projected_omega(
        self, inertia: npt.NDArray[np.float64], momentum: npt.NDArray[np.float64], phase: str
    ) -> npt.NDArray[np.float64] | None:
        """Refuse invalid inertia before changing fields or energy."""
        try:
            if admitted_inertia(inertia, self.cfg.solvers.pgs_i_cond_rel) is None:
                raise np.linalg.LinAlgError("inertia not well-conditioned SPD")
            if momentum.shape != (3,):
                raise np.linalg.LinAlgError("expected a three-component angular momentum")
            omega = np.asarray(np.linalg.solve(inertia, momentum), dtype=np.float64)
            if not np.all(np.isfinite(omega)):
                raise np.linalg.LinAlgError("nonfinite angular velocity")
            return omega
        except np.linalg.LinAlgError as error:
            self._record_failure("KIN_INVALID_OPERATOR", f"{phase}: {error}")
            return None

    def project_velocity(
        self, vel_arr: npt.NDArray[np.float64], *, incoming_velocity: npt.ArrayLike | None = None
    ) -> "RigidFrame | None":
        """Project at the current pose; price only actual incoming cleanup.

        A failed projection sets pgs_fail and returns no frame.
        A kick-aware caller supplies its untouched pre-kick velocity. Its
        inadmissible part is real cleanup; force-created trial modes do no
        rigid virtual work. None retains standalone signed projection loss.
        """
        _bi = self.indices
        _mB = self.masses
        _incoming = None
        if incoming_velocity is not None:
            _incoming = np.asarray(incoming_velocity)
            if _incoming.shape != vel_arr.shape or _incoming.dtype != np.dtype(float):
                raise ValueError("matching float64 incoming rigid velocity required")
            # Gather only this body before any destination write. Both live
            # producers already own this pre-kick field; no full copy
            # needed.
            _ivx = _incoming[_bi]
            _ivy = _incoming[_bi + self.n_vertices]
            _ivz = _incoming[_bi + 2 * self.n_vertices]
            if not all(np.all(np.isfinite(values)) for values in (_ivx, _ivy, _ivz)):
                raise ValueError("finite incoming rigid velocity required")
        _vx = vel_arr[_bi]
        _vy = vel_arr[_bi + self.n_vertices]
        _vz = vel_arr[_bi + 2 * self.n_vertices]
        if _incoming is None:
            _ke_pre = 0.5 * float(np.sum(_mB * (_vx**2 + _vy**2 + _vz**2)))
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                _ke_pre = 0.5 * float(np.sum(_mB * (_ivx**2 + _ivy**2 + _ivz**2)))
            if not math.isfinite(_ke_pre):
                raise ValueError("finite incoming rigid kinetic energy required")
        _ua = as_array(self.displacement.vec)
        _px = self.reference[:, 0] + _ua[_bi]
        _py = self.reference[:, 1] + _ua[_bi + self.n_vertices]
        _pz = self.reference[:, 2] + _ua[_bi + 2 * self.n_vertices]
        _xc = np.array([np.sum(_mB * _px), np.sum(_mB * _py), np.sum(_mB * _pz)]) / self.mass
        _rx = _px - _xc[0]
        _ry = _py - _xc[1]
        _rz = _pz - _xc[2]

        def velocity_moments(
            vx: npt.NDArray[np.float64], vy: npt.NDArray[np.float64], vz: npt.NDArray[np.float64]
        ) -> tuple[npt.NDArray[np.float64], float, float, float]:
            """Return the mass-averaged velocity and angular momentum."""
            return (
                np.array([np.sum(_mB * vx), np.sum(_mB * vy), np.sum(_mB * vz)]) / self.mass,
                float(np.sum(_mB * (_ry * vz - _rz * vy))),
                float(np.sum(_mB * (_rz * vx - _rx * vz))),
                float(np.sum(_mB * (_rx * vy - _ry * vx))),
            )

        _Vc, _Lx, _Ly, _Lz = velocity_moments(_vx, _vy, _vz)
        _r2 = _rx**2 + _ry**2 + _rz**2
        _I = np.array(
            [
                [
                    float(np.sum(_mB * (_r2 - _rx * _rx))),
                    float(np.sum(-_mB * _rx * _ry)),
                    float(np.sum(-_mB * _rx * _rz)),
                ],
                [
                    float(np.sum(-_mB * _ry * _rx)),
                    float(np.sum(_mB * (_r2 - _ry * _ry))),
                    float(np.sum(-_mB * _ry * _rz)),
                ],
                [
                    float(np.sum(-_mB * _rz * _rx)),
                    float(np.sum(-_mB * _rz * _ry)),
                    float(np.sum(_mB * (_r2 - _rz * _rz))),
                ],
            ]
        )
        _om = self.projected_omega(_I, np.array([_Lx, _Ly, _Lz]), "velocity projection")
        if _om is None:
            return None
        if _incoming is not None:
            _iVc, _iLx, _iLy, _iLz = velocity_moments(_ivx, _ivy, _ivz)
            _iom = self.projected_omega(
                _I, np.array([_iLx, _iLy, _iLz]), "incoming velocity projection"
            )
            if _iom is None:
                return None
            _irvx = _iVc[0] + _iom[1] * _rz - _iom[2] * _ry
            _irvy = _iVc[1] + _iom[2] * _rx - _iom[0] * _rz
            _irvz = _iVc[2] + _iom[0] * _ry - _iom[1] * _rx
            with np.errstate(over="ignore", invalid="ignore"):
                _incoming_ke_post = 0.5 * float(np.sum(_mB * (_irvx**2 + _irvy**2 + _irvz**2)))
            if not math.isfinite(_incoming_ke_post):
                raise ValueError("finite projected incoming rigid kinetic energy required")
        vel_arr[_bi] = _Vc[0] + _om[1] * _rz - _om[2] * _ry
        vel_arr[_bi + self.n_vertices] = _Vc[1] + _om[2] * _rx - _om[0] * _rz
        vel_arr[_bi + 2 * self.n_vertices] = _Vc[2] + _om[0] * _ry - _om[1] * _rx
        if _incoming is None:
            _vx = vel_arr[_bi]
            _vy = vel_arr[_bi + self.n_vertices]
            _vz = vel_arr[_bi + 2 * self.n_vertices]
            _ke_post = 0.5 * float(np.sum(_mB * (_vx**2 + _vy**2 + _vz**2)))
        else:
            _ke_post = _incoming_ke_post
        _dke = _ke_pre - _ke_post
        _ke_tol = 256.0 * np.finfo(float).eps * max(_ke_pre, _ke_post, 1.0)
        if _dke < -_ke_tol:
            self.state.pose["ke_gain"] += -_dke
        self.state.dissipation += _dke
        self.energy_transfers.artif += _dke

        return RigidFrame(_xc, _Vc, _om, _I, _rx, _ry, _rz)

    def _contact_selection(
        self,
        points: npt.NDArray[np.float64],
        lower: npt.NDArray[np.float64],
        upper: npt.NDArray[np.float64],
        normals: npt.NDArray[np.float64],
        offsets: npt.NDArray[np.float64],
    ) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.float64]] | None:
        """Return selected nodes and their nearest plane normals."""
        candidates = np.flatnonzero(np.all((points >= lower) & (points <= upper), axis=1))
        if not candidates.size:
            return None
        signed = points[candidates] @ normals.T - offsets
        deep = signed.max(axis=1) < -self.handover_depth
        selected = candidates[deep]
        if not selected.size:
            return None
        return selected, normals[np.argmax(signed[deep], axis=1)]

    def apply_contact(
        self,
        frame: "RigidFrame | None",
        vel_arr: npt.NDArray[np.float64],
        *,
        rhs_arr: npt.NDArray[np.float64],
        internal_force: npt.NDArray[np.float64],
        dt_step: float,
        momentum: "MomentumAccount | None" = None,
    ) -> float:
        """Apply trial KIN correction; return projectile z impulse [N s].

        Zero is returned when KIN is disabled or no frame is supplied.
        Rejection is recorded in pgs_fail/pgs_forensic and can leave trial
        velocities and diagnostics changed. The caller must check those
        flags; the returned impulse alone is not a success verdict or a
        rollback.
        """
        if frame is None or not self.cfg.contact.kin_contact:
            return 0.0
        impulse_z = 0.0
        _bi = self.indices
        _xc, _Vc, _om, _I = frame.center, frame.velocity, frame.omega, frame.inertia
        _rx, _ry, _rz = frame.rx, frame.ry, frame.rz
        if self.state.hull[0] is None:
            _bref = self.reference
            self.state.hull[0] = (ConvexHull(_bref).simplices.copy(),)
        _simp = self.state.hull[0][0]
        _ua = as_array(self.displacement.vec)
        _bp = np.stack(
            [
                self.reference[:, 0] + _ua[_bi],
                self.reference[:, 1] + _ua[_bi + self.n_vertices],
                self.reference[:, 2] + _ua[_bi + 2 * self.n_vertices],
            ],
            axis=1,
        )
        _tri = _bp[_simp]  # (F,3,3)
        _fn = np.cross(_tri[:, 1] - _tri[:, 0], _tri[:, 2] - _tri[:, 0])
        _fnn = np.linalg.norm(_fn, axis=1)
        _ok = _fnn > 1e-18
        _fn = _fn[_ok] / _fnn[_ok, None]
        _fc = _tri[_ok].mean(axis=1)
        _bc = _bp.mean(axis=0)
        _flip = np.einsum("fi,fi->f", _fn, _fc - _bc) < 0.0
        _fn[_flip] *= -1.0  # outward
        _fb = np.einsum("fi,fi->f", _fn, _fc)
        self.state.planes[0] = (_fn, _fb)  # published for the next step's reverse pass
        _lo = _bp.min(axis=0) - self.contact_length
        _hi = _bp.max(axis=0) + self.contact_length
        _pidx = self.plate_indices
        _px = np.stack(
            [
                _ua[_pidx] + self.plate_reference[:, 0],
                _ua[_pidx + self.n_vertices] + self.plate_reference[:, 1],
                _ua[_pidx + 2 * self.n_vertices] + self.plate_reference[:, 2],
            ],
            axis=1,
        )
        selection = self._contact_selection(_px, _lo, _hi, _fn, _fb)
        if selection is not None:
            _ci, _nf = selection
            self.state.kin["n_rows_max"] = max(self.state.kin["n_rows_max"], int(_ci.size))
            _kav = np.concatenate([_pidx[_ci], _bi])

            def _kke() -> float:
                return 0.5 * float(
                    np.sum(
                        self.nodal_mass.array[_kav]
                        * (
                            vel_arr[_kav] ** 2
                            + vel_arr[_kav + self.n_vertices] ** 2
                            + vel_arr[_kav + 2 * self.n_vertices] ** 2
                        )
                    )
                )

            _kepre = _kke()
            _v0s = np.stack(
                [
                    vel_arr[_kav],
                    vel_arr[_kav + self.n_vertices],
                    vel_arr[_kav + 2 * self.n_vertices],
                ],
                axis=1,
            ).copy()
            _rk = _px[_ci] - _xc  # lever arms
            _VB = np.array(_Vc, dtype=np.float64)
            _OM = np.array(_om, dtype=np.float64)
            _Isym = admitted_inertia(_I, self.cfg.solvers.pgs_i_cond_rel)
            _ns = _pidx[_ci]
            _ms = self.nodal_mass.array[_ns]
            _target_dofs = _ns[:, None] + self.n_vertices * np.arange(3)
            _target_inverse = self.nodal_mass.inverse[_target_dofs]
            # Reject the operator before any velocity or work write.
            invalid_operator = (
                "inertia not SPD, or nonfinite/nonpositive KIN diagonal, mass or geometry"
            )
            if _Isym is None or not (
                np.all(np.isfinite(_ms))
                and np.all(_ms > 0.0)
                and np.all(np.isfinite(_target_inverse))
                and np.all(_target_inverse >= 0.0)
                and math.isfinite(self.mass)
                and self.mass > 0.0
                and np.all(np.isfinite(_nf))
                and np.all(np.isfinite(_rk))
            ):
                self._record_failure("KIN_INVALID_OPERATOR", invalid_operator)
                return 0.0
            # Unconstrained isotropic rows retain their defined summation
            # order. Fixed/orphan-frozen components contribute zero
            # compliance; a fully fixed target is still a valid contact
            # obstacle.
            _unconstrained = np.all(_target_inverse == (1.0 / _ms)[:, None], axis=1)
            _target_compliance = np.einsum("ki,ki->k", _nf * _nf, _target_inverse)
            _target_compliance[_unconstrained] = 1.0 / _ms[_unconstrained]
            _rxn = np.cross(_rk, _nf)
            # rotational compliance via a SOLVE, not an inverse
            _Iy = np.linalg.solve(_Isym, _rxn.T).T
            _Dk = _target_compliance + 1.0 / self.mass + np.einsum("ki,ki->k", _rxn, _Iy)
            if not (np.all(np.isfinite(_Dk)) and np.all(_Dk > 0.0)):
                self._record_failure("KIN_INVALID_OPERATOR", invalid_operator)
                return 0.0

            # Each normal velocity tolerance [m/s] combines the allowed
            # gap divided by dt and the row's roundoff bound. Dividing by
            # the effective compliance gives the impulse tolerance [N s].
            _katol_phi: list[float] = []
            _katol_lam: list[float] = []
            _gap_atol = self.cfg.solvers.pgs_kin_gap_rel * abs(float(self.handover_depth))
            for _q in range(_ci.size):
                _vs0 = np.array(
                    [
                        vel_arr[_ns[_q]],
                        vel_arr[_ns[_q] + self.n_vertices],
                        vel_arr[_ns[_q] + 2 * self.n_vertices],
                    ]
                )
                _vb0 = _VB + np.cross(_OM, _rk[_q])
                _g0 = float(_nf[_q] @ (_vs0 - _vb0))
                if not math.isfinite(_g0):
                    self._record_failure(
                        "KIN_INVALID_OPERATOR", "nonfinite initial KIN row velocity"
                    )
                    return 0.0
                _fek = (
                    self.cfg.solvers.pgs_fe_factor
                    * self.cfg.solvers.pgs_dbl_eps
                    * float(np.abs(_nf[_q] * _vs0).sum() + np.abs(_nf[_q] * _vb0).sum())
                )
                _apk = _gap_atol / max(dt_step, 1e-300) + _fek
                _katol_phi.append(_apk)
                _katol_lam.append(_apk / float(_Dk[_q]))

            _lam = np.zeros(_ci.size)
            _kin_ok = False
            _swp = -1
            _prim = _comp = _rmaxk = 0.0
            for _swp in range(self.cfg.solvers.pgs_kin_max_sweeps):
                for _q in range(_ci.size):
                    _vs = np.array(
                        [
                            vel_arr[_ns[_q]],
                            vel_arr[_ns[_q] + self.n_vertices],
                            vel_arr[_ns[_q] + 2 * self.n_vertices],
                        ]
                    )
                    _vbq = _VB + np.cross(_OM, _rk[_q])
                    _gv = float(_nf[_q] @ (_vs - _vbq))
                    _new = max(0.0, _lam[_q] - _gv / _Dk[_q])
                    _dl = _new - _lam[_q]
                    if _dl != 0.0:
                        _lam[_q] = _new
                        _imp = _dl * _nf[_q]
                        if _unconstrained[_q]:
                            vel_arr[_ns[_q]] += _imp[0] / _ms[_q]
                            vel_arr[_ns[_q] + self.n_vertices] += _imp[1] / _ms[_q]
                            vel_arr[_ns[_q] + 2 * self.n_vertices] += _imp[2] / _ms[_q]
                        else:
                            # Do not even write prescribed components.
                            _free = _target_inverse[_q] > 0.0
                            vel_arr[_target_dofs[_q, _free]] += (
                                _imp[_free] * _target_inverse[_q, _free]
                            )
                        _VB -= _imp / self.mass
                        _OM -= np.linalg.solve(_Isym, np.cross(_rk[_q], _imp))
                # Residuals from the FINAL shared rigid
                # state after the complete sweep. Every impulse updates
                # _VB/_OM, so on this block rows perturb one another BY
                # CONSTRUCTION and a row-local test can never see it.
                # Per-row gate: stationarity, primal
                # feasibility and complementarity all gate convergence
                # inside pgs_row_ok. _prim/_comp are the published
                # worst-case values of those quantities.
                _prim = 0.0
                _comp = 0.0
                _rmaxk = 0.0
                _rows_ok = True
                for _q in range(_ci.size):
                    _vs = np.array(
                        [
                            vel_arr[_ns[_q]],
                            vel_arr[_ns[_q] + self.n_vertices],
                            vel_arr[_ns[_q] + 2 * self.n_vertices],
                        ]
                    )
                    _phi = float(_nf[_q] @ (_vs - (_VB + np.cross(_OM, _rk[_q]))))
                    _ok_q, _R_q, _ = pgs_row_ok(
                        float(_lam[_q]),
                        _phi,
                        float(_Dk[_q]),
                        _katol_lam[_q],
                        _katol_phi[_q],
                        rtol=self.cfg.solvers.pgs_rtol,
                    )
                    if not _ok_q:
                        _rows_ok = False
                    if _R_q > _rmaxk:
                        _rmaxk = _R_q
                    if math.isfinite(_phi):
                        _prim = max(_prim, -_phi)
                        _comp = max(_comp, abs(_lam[_q] * _phi))
                    else:
                        _rows_ok = False
                if _rows_ok:
                    _kin_ok = True
                    break
            # Publish only when a sweep actually ran; a
            # rejected operator must not republish the previous entry's
            # residuals as if they described this one.
            if _swp >= 0:
                self.state.kin["sweeps_max"] = max(self.state.kin["sweeps_max"], _swp + 1)
                self.state.kin["primal_max"] = max(self.state.kin.get("primal_max", 0.0), _prim)
                self.state.kin["comp_max"] = max(self.state.kin.get("comp_max", 0.0), _comp)
                self.state.kin["resid_max"] = max(self.state.kin.get("resid_max", 0.0), _rmaxk)
            if not _kin_ok:
                self.state.kin["nonconverged"] = self.state.kin.get("nonconverged", 0) + 1
                self._record_failure(
                    "KIN_PGS_NONCONVERGED",
                    f"max_projected_residual={_rmaxk:.6e}",
                )
            if not (
                np.all(np.isfinite(vel_arr[_kav]))
                and np.all(np.isfinite(vel_arr[_kav + self.n_vertices]))
                and np.all(np.isfinite(vel_arr[_kav + 2 * self.n_vertices]))
                and np.all(np.isfinite(_VB))
                and np.all(np.isfinite(_OM))
                and np.all(np.isfinite(_lam))
            ):
                self._record_failure(
                    "KIN_NONFINITE_VELOCITY",
                    "nonfinite velocity, rigid state or multiplier after the KIN impulse solve",
                )
            # write back bullet nodal velocities from the updated rigid
            # state
            vel_arr[_bi] = _VB[0] + _OM[1] * _rz - _OM[2] * _ry
            vel_arr[_bi + self.n_vertices] = _VB[1] + _OM[2] * _rx - _OM[0] * _rz
            vel_arr[_bi + 2 * self.n_vertices] = _VB[2] + _OM[0] * _ry - _OM[1] * _rx
            _kdke = _kepre - _kke()
            # Energy transfers are booked only for a CONVERGED solve.
            # A rejected trial must not leave energy-transfer residue; full
            # velocity/state restoration needs the S_trial transaction.
            if _kin_ok:
                self.energy_transfers.kc += _kdke
                if not np.all(_unconstrained):
                    # External support supplies the opposite impulse on
                    # blocked components. Its work is zero for this
                    # driver's stationary supports. Keep it separate from
                    # signed net kinetic arrest (kc), never double-book
                    # energy.
                    _reaction = -(_lam[:, None] * _nf) * (_target_inverse == 0.0)
                    for _axis, _value in zip("xyz", _reaction.sum(axis=0)):
                        _key = "support_impulse_" + _axis
                        self.state.kin[_key] = self.state.kin.get(_key, 0.0) + float(_value)
                    self.state.kin["support_work"] = self.state.kin.get(
                        "support_work", 0.0
                    ) + float(np.sum(_reaction * _v0s[: len(_ns)]))
            # Kinematic-contact impulses change projectile momentum;
            # retain their multiplier-based impulse independently.
            if _kin_ok:
                # Independent multiplier impulse, not measured Δvelocity.
                _target_impulses = _lam[:, None] * _nf
                impulse_z -= float(_target_impulses[:, 2].sum())
                if momentum is not None:
                    momentum.kin_impulses(_target_impulses, _target_inverse)
                if _kdke < 0.0:
                    self.state.kin["KEinj_kc"] += -_kdke
            _v1s = np.stack(
                [
                    vel_arr[_kav],
                    vel_arr[_kav + self.n_vertices],
                    vel_arr[_kav + 2 * self.n_vertices],
                ],
                axis=1,
            )
            _dvk = _v1s - _v0s
            # internal_force is the caller's effective internal force.
            _wxf_k = dt_step * float(
                np.sum(
                    np.stack(
                        [
                            internal_force[_kav],
                            internal_force[_kav + self.n_vertices],
                            internal_force[_kav + 2 * self.n_vertices],
                        ],
                        axis=1,
                    )
                    * _dvk
                )
            )
            _wxr_k = dt_step * float(
                np.sum(
                    np.stack(
                        [
                            rhs_arr[_kav],
                            rhs_arr[_kav + self.n_vertices],
                            rhs_arr[_kav + 2 * self.n_vertices],
                        ],
                        axis=1,
                    )
                    * _dvk
                )
            )
            # Both products belong to this accepted kick/drift. The
            # deferred half-difference must not use the following dt. This
            # bookkeeping tuple is not a general rigid-pose work theorem.
            self.state.cross_term[0] = (_wxr_k + _wxf_k, _wxf_k, dt_step)
            self.state.kin["lam_max"] = max(
                self.state.kin["lam_max"], float(np.abs(_lam).max()) if _lam.size else 0.0
            )

        return impulse_z

    def check_contact_velocity(
        self, frame: "RigidFrame | None", vel_arr: npt.NDArray[np.float64], *, dt_step: float
    ) -> bool:
        """Recheck KIN primal feasibility after DC, at the unchanged pose.

        The caller supplies its admitted finite positive ``dt_step`` and
        keeps the start pose unchanged. Use this step's ``apply_contact``
        planes and the final velocity field with its existing configured
        gap/roundoff allowance. This read-only gate applies no impulse and
        claims no joint KIN/DC minimizer. The caller must refuse before
        drift and restore its accepted state when a later velocity writer
        invalidates KIN.
        """
        if not self.cfg.contact.kin_contact:
            return True
        if self.pgs_fail[0] is not None:
            return False
        if frame is None or self.state.planes[0] is None:
            return True
        normals, offsets = self.state.planes[0]
        ua = as_array(self.displacement.vec)
        nv = self.n_vertices
        body = np.stack(
            (
                self.reference[:, 0] + ua[self.indices],
                self.reference[:, 1] + ua[self.indices + nv],
                self.reference[:, 2] + ua[self.indices + 2 * nv],
            ),
            axis=1,
        )
        target = self.plate_indices
        points = np.stack(
            (
                self.plate_reference[:, 0] + ua[target],
                self.plate_reference[:, 1] + ua[target + nv],
                self.plate_reference[:, 2] + ua[target + 2 * nv],
            ),
            axis=1,
        )
        lower = body.min(axis=0) - self.contact_length
        upper = body.max(axis=0) + self.contact_length
        selection = self._contact_selection(points, lower, upper, normals, offsets)
        if selection is None:
            return True
        selected, row_normals = selection
        body_velocity = np.stack(
            (vel_arr[self.indices], vel_arr[self.indices + nv], vel_arr[self.indices + 2 * nv]),
            axis=1,
        )
        translation = np.sum(self.masses[:, None] * body_velocity, axis=0) / self.mass
        relative = np.stack((frame.rx, frame.ry, frame.rz), axis=1)
        momentum = np.sum(self.masses[:, None] * np.cross(relative, body_velocity), axis=0)
        omega = self.projected_omega(frame.inertia, momentum, "final KIN/DC feasibility")
        if omega is None:
            return False
        gap_rate = (
            self.cfg.solvers.pgs_kin_gap_rel
            * abs(float(self.handover_depth))
            / max(dt_step, 1e-300)
        )
        for local, normal in zip(selected, row_normals):
            node = target[local]
            vs = vel_arr[node + nv * np.arange(3)]
            vb = translation + np.cross(omega, points[local] - frame.center)
            phi = float(normal @ (vs - vb))
            allowance = (
                gap_rate
                + self.cfg.solvers.pgs_fe_factor
                * self.cfg.solvers.pgs_dbl_eps
                * float(np.abs(normal * vs).sum() + np.abs(normal * vb).sum())
            )
            if not (math.isfinite(phi) and math.isfinite(allowance) and phi >= -allowance):
                self._record_failure(
                    "KIN_DC_INCOMPATIBLE",
                    f"node={node} final_gap_rate={phi:.6e} tolerance={allowance:.6e}",
                )
                return False
        return True

    def project_pose(
        self,
        vel_arr: npt.NDArray[np.float64],
        *,
        dt_step: float,
        trajectory: dict[str, Any] | None = None,
    ) -> bool:
        """Replace the driver's Euler prediction by a torque-free drift.

        The prediction is x_pred=x_old+dt*v with post-kick velocities. Its
        momentum is therefore the OLD-geometry post-kick momentum. Fit only
        that old pose; projecting Euler-predicted positions first would
        alter angular momentum before reconstructing the velocity field.
        All work is staged before either field or signed energy accounting
        publishes.
        """
        try:
            dt_step = float(dt_step)
            if not math.isfinite(dt_step):
                raise np.linalg.LinAlgError("nonfinite rigid drift increment")
            _ua_pose = as_array(self.displacement.vec)
            if not (_ua_pose.flags.writeable and vel_arr.flags.writeable):
                raise ValueError("rigid drift fields must be writable")
            _x_pred = np.stack(
                [
                    self.reference[:, 0] + _ua_pose[self.indices],
                    self.reference[:, 1] + _ua_pose[self.indices + self.n_vertices],
                    self.reference[:, 2] + _ua_pose[self.indices + 2 * self.n_vertices],
                ],
                axis=1,
            )
            _velocity = np.stack(
                [
                    vel_arr[self.indices],
                    vel_arr[self.indices + self.n_vertices],
                    vel_arr[self.indices + 2 * self.n_vertices],
                ],
                axis=1,
            )
            if not (np.all(np.isfinite(_x_pred)) and np.all(np.isfinite(_velocity))):
                raise np.linalg.LinAlgError("nonfinite rigid drift fields")
            _xc_pose = np.sum(self.masses[:, None] * _x_pred, axis=0) / self.mass
            _y_pose = _x_pred - _xc_pose
            _ke_pose_pre = 0.5 * float(np.sum(self.masses * np.sum(_velocity * _velocity, axis=1)))
            _Vc_pose = np.sum(self.masses[:, None] * _velocity, axis=0) / self.mass
            _L_pose = np.sum(self.masses[:, None] * np.cross(_y_pose, _velocity - _Vc_pose), axis=0)
            _x_old = _x_pred - dt_step * _velocity
            _xc_old = np.sum(self.masses[:, None] * _x_old, axis=0) / self.mass
            _H_pose = np.einsum("i,ij,ik->jk", self.masses, self.relative, _x_old - _xc_old)
            _Uk, _, _Vtk = np.linalg.svd(_H_pose)
            _R_old = _Vtk.T @ _Uk.T
            if np.linalg.det(_R_old) < 0.0:
                _Vtk[-1, :] *= -1.0
                _R_old = _Vtk.T @ _Uk.T
            _r2_body = np.sum(self.relative * self.relative, axis=1)
            _I_body = np.eye(3) * np.sum(self.masses * _r2_body) - np.einsum(
                "i,ij,ik->jk", self.masses, self.relative, self.relative
            )
            _path: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] | None = (
                [] if trajectory is not None else None
            )
            _increment, _L_body = _torque_free_rotation(
                _I_body, _R_old.T @ _L_pose, dt_step, self.cfg.solvers.pgs_i_cond_rel, path=_path
            )
            _R_new = _R_old @ _increment
            _r_pose = self.relative @ _R_new.T
            _x_rigid = _xc_pose + _r_pose
            _om_pose = _R_new @ np.linalg.solve(_I_body, _L_body)
            _v_rigid = _Vc_pose + np.cross(np.broadcast_to(_om_pose, _r_pose.shape), _r_pose)
            _ke_pose_post = 0.5 * float(np.sum(self.masses * np.sum(_v_rigid * _v_rigid, axis=1)))
            if not (
                np.all(np.isfinite(_x_rigid))
                and np.all(np.isfinite(_v_rigid))
                and math.isfinite(_ke_pose_pre)
                and math.isfinite(_ke_pose_post)
            ):
                raise np.linalg.LinAlgError("nonfinite rigid drift state")
            _pose_corr = float(np.max(np.linalg.norm(_x_rigid - _x_pred, axis=1)))
            if not math.isfinite(_pose_corr):
                raise np.linalg.LinAlgError("nonfinite rigid drift correction")
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            self._record_failure("KIN_INVALID_OPERATOR", f"pose drift: {error}")
            return False
        self.state.pose["max_position_correction"] = max(
            self.state.pose["max_position_correction"], _pose_corr
        )
        _pose_tol = 128.0 * np.finfo(float).eps * max(float(np.max(np.abs(_x_rigid))), 1.0)
        if _pose_corr > _pose_tol:
            self.state.pose["projection_events"] += 1
        _ua_pose[self.indices] = _x_rigid[:, 0] - self.reference[:, 0]
        _ua_pose[self.indices + self.n_vertices] = _x_rigid[:, 1] - self.reference[:, 1]
        _ua_pose[self.indices + 2 * self.n_vertices] = _x_rigid[:, 2] - self.reference[:, 2]

        vel_arr[self.indices] = _v_rigid[:, 0]
        vel_arr[self.indices + self.n_vertices] = _v_rigid[:, 1]
        vel_arr[self.indices + 2 * self.n_vertices] = _v_rigid[:, 2]
        _dke_pose = _ke_pose_pre - _ke_pose_post
        _ke_pose_tol = 256.0 * np.finfo(float).eps * max(_ke_pose_pre, _ke_pose_post, 1.0)
        if _dke_pose < -_ke_pose_tol:
            self.state.pose["ke_gain"] += -_dke_pose
        self.state.dissipation += _dke_pose
        self.energy_transfers.artif += _dke_pose
        if trajectory is not None and _path is not None:
            # Only a private prospective owner requests this ephemeral
            # receipt. The ordinary drift performs the identical arithmetic
            # above.
            trajectory.update(
                old_rotation=_R_old.copy(),
                old_center=_xc_old.copy(),
                new_center=_xc_pose.copy(),
                substeps=tuple(_path),
                relative=self.relative,
            )
        return True
