"""Whole-cell impulse geometry; point locations come from the certificate.

The ratio q = det(J_current)/det(J_reference) is dimensionless. Its nodal
gradient has units 1/m, so a row g.v has units 1/s like the stretch rows.
Reference maps are certified independently by CellAdmissibility.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.fem import validity
from imppy.fem.admissibility import CellAdmissibility, resolve_cell_unknowns

if TYPE_CHECKING:
    from typing import TypeAlias

    from imppy.config import Config
    from imppy.fem.colour_transport import ColourSweep
    from imppy.regncontrol.coarse_impulse import ProjectionResult
    from imppy.regncontrol.distributed import DistributedRegnControl
    from imppy.regncontrol.kernels import (
        PackedImpulseRows,
        PreparedImpulse,
        RegnControlKernels,
        _Check,
        _Packed,
        _Row,
    )

    _Floats = npt.NDArray[np.float64]
    _Indices = npt.NDArray[np.int64]
    _AcceptedHint = tuple[_Floats, npt.NDArray[np.generic], int]
    _RowBlock: TypeAlias = PackedImpulseRows | list[_Row]
    _Owners = list[int] | _Indices
    _SolveResult = tuple[bool, int, float, float, float, bool]


def _cell_jacobians_scalar(
    reference: npt.NDArray[np.float64],
    current: npt.NDArray[np.float64],
    points: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return ratios and full nodal derivatives, including singular trials.

    No inverse of the current Jacobian: cofactor columns are cross
    products. The signed reference denominator preserves mirrored local
    node ordering.
    """
    reference, current, points = (np.asarray(a, dtype=float) for a in (reference, current, points))
    if (
        reference.ndim != 3
        or reference.shape[1:] not in ((8, 3), (6, 3), (4, 3))
        or current.shape != reference.shape
        or points.shape != (len(reference), 3)
    ):
        raise ValueError("invalid cell point geometry shapes")
    if not all(np.isfinite(a).all() for a in (reference, current, points)):
        raise ValueError("nonfinite cell point geometry")
    n, nv, _ = reference.shape
    ratios, gradients = np.empty(n), np.empty_like(reference)
    for i, point in enumerate(points):
        if nv == 8:
            if np.any(np.abs(point) > 1.0):
                raise ValueError("hex point outside reference cell")
            g = validity._hex_grad_N(*point)
        elif nv == 6:
            if min(point[:2]) < 0.0 or sum(point[:2]) > 1.0 or abs(point[2]) > 1.0:
                raise ValueError("wedge point outside reference cell")
            g = validity._wedge_grads(*point)
        else:
            if min(point) < 0.0 or sum(point) > 1.0:
                raise ValueError("tet point outside reference cell")
            g = np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        # Explicit vertex accumulation is mirrored by the native kernel.
        jac = np.zeros((3, 3))
        ref = np.zeros((3, 3))
        for a in range(nv):
            jac += current[i, a, :, None] * g[a, None, :]
            ref += reference[i, a, :, None] * g[a, None, :]
        cof = np.column_stack(
            (
                np.cross(jac[:, 1], jac[:, 2]),
                np.cross(jac[:, 2], jac[:, 0]),
                np.cross(jac[:, 0], jac[:, 1]),
            )
        )
        ref_cof = np.cross(ref[:, 1], ref[:, 2])
        det_ref = (ref[0, 0] * ref_cof[0] + ref[1, 0] * ref_cof[1]) + ref[2, 0] * ref_cof[2]
        if not np.isfinite(det_ref) or det_ref == 0.0:
            raise ValueError("singular cell point reference")
        ratios[i] = (
            (jac[0, 0] * cof[0, 0] + jac[1, 0] * cof[1, 0]) + jac[2, 0] * cof[2, 0]
        ) / det_ref
        for a in range(nv):
            for c in range(3):
                gradients[i, a, c] = (
                    (g[a, 0] * cof[c, 0] + g[a, 1] * cof[c, 1]) + g[a, 2] * cof[c, 2]
                ) / det_ref
    if not np.isfinite(ratios).all() or not np.isfinite(gradients).all():
        raise ValueError("nonfinite cell Jacobian/gradient")
    return ratios, gradients


def _cell_jacobians_batched(
    reference: npt.NDArray[np.float64],
    current: npt.NDArray[np.float64],
    points: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
    """Batch independent points in bounded blocks; keep vertex sum order.

    None declines to the scalar implementation for its original errors.
    Outputs remain private until the complete batch passes every check.
    """
    n, nv, _ = reference.shape
    ratios, gradients = np.empty(n), np.empty_like(reference)
    for first in range(0, n, 32):
        take = slice(first, first + 32)
        p = points[take]
        if nv == 8:
            if np.any(np.abs(p) > 1.0):
                return None
            s = validity._HEX_CORNERS
            g = np.empty((len(p), nv, 3))
            g[:, :, 0] = (
                s[:, 0] * (1.0 + s[:, 1] * p[:, 1, None]) * (1.0 + s[:, 2] * p[:, 2, None]) / 8.0
            )
            g[:, :, 1] = (
                (1.0 + s[:, 0] * p[:, 0, None]) * s[:, 1] * (1.0 + s[:, 2] * p[:, 2, None]) / 8.0
            )
            g[:, :, 2] = (
                (1.0 + s[:, 0] * p[:, 0, None]) * (1.0 + s[:, 1] * p[:, 1, None]) * s[:, 2] / 8.0
            )
        elif nv == 6:
            if (
                np.any(p[:, :2] < 0.0)
                or np.any(p[:, 0] + p[:, 1] > 1.0)
                or np.any(np.abs(p[:, 2]) > 1.0)
            ):
                return None
            bary = np.column_stack(((1.0 - p[:, 0]) - p[:, 1], p[:, 0], p[:, 1]))
            d = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
            g = np.empty((len(p), nv, 3))
            g[:, :3, :2] = d * 0.5 * (1.0 - p[:, 2, None, None])
            g[:, 3:, :2] = d * 0.5 * (1.0 + p[:, 2, None, None])
            g[:, :3, 2], g[:, 3:, 2] = -0.5 * bary, 0.5 * bary
        else:
            if np.any(p < 0.0) or np.any(p[:, 0] + p[:, 1] + p[:, 2] > 1.0):
                return None
            g = np.broadcast_to(
                np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                (len(p), nv, 3),
            )
        jac, ref = np.zeros((len(p), 3, 3)), np.zeros((len(p), 3, 3))
        for a in range(nv):
            jac += current[take, a, :, None] * g[:, a, None, :]
            ref += reference[take, a, :, None] * g[:, a, None, :]
        cof = np.stack(
            (
                np.cross(jac[:, :, 1], jac[:, :, 2]),
                np.cross(jac[:, :, 2], jac[:, :, 0]),
                np.cross(jac[:, :, 0], jac[:, :, 1]),
            ),
            axis=2,
        )
        rc = np.cross(ref[:, :, 1], ref[:, :, 2])
        det = (ref[:, 0, 0] * rc[:, 0] + ref[:, 1, 0] * rc[:, 1]) + ref[:, 2, 0] * rc[:, 2]
        if np.any(det == 0.0) or not np.isfinite(det).all():
            return None
        ratios[take] = (
            (jac[:, 0, 0] * cof[:, 0, 0] + jac[:, 1, 0] * cof[:, 1, 0])
            + jac[:, 2, 0] * cof[:, 2, 0]
        ) / det
        gradients[take] = (
            (g[:, :, 0, None] * cof[:, None, :, 0] + g[:, :, 1, None] * cof[:, None, :, 1])
            + g[:, :, 2, None] * cof[:, None, :, 2]
        ) / det[:, None, None]
    if not np.isfinite(ratios).all() or not np.isfinite(gradients).all():
        return None
    return ratios, gradients


def cell_jacobians_reference(
    reference: npt.NDArray[np.float64],
    current: npt.NDArray[np.float64],
    points: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return ratios and nodal derivatives; keep scalar errors/FP modes."""
    reference, current, points = (np.asarray(a, dtype=float) for a in (reference, current, points))
    if (
        reference.ndim == 3
        and reference.shape[1:] in ((8, 3), (6, 3), (4, 3))
        and current.shape == reference.shape
        and points.shape == (len(reference), 3)
        and len(reference) >= 4
        and all(np.isfinite(a).all() for a in (reference, current, points))
        and np.geterr() == dict(divide="warn", over="warn", under="ignore", invalid="warn")
    ):
        result = None
        try:
            with np.errstate(all="ignore"):
                result = _cell_jacobians_batched(reference, current, points)
        except MemoryError:
            pass  # The failed private frame dies before the scalar allocation.
        if result is not None:
            return result
    return _cell_jacobians_scalar(reference, current, points)


@dataclass(frozen=True, slots=True)
class CellImpulseGeometry:
    """Fixed active membership/reference data, private endpoint scratch."""

    elements: np.ndarray
    vertices: np.ndarray
    reference: np.ndarray
    coefficients: np.ndarray
    scale: np.ndarray
    witness: Callable[..., Any]
    endpoint: np.ndarray
    reference_reserve: npt.NDArray[np.float64] | None = None


@dataclass(slots=True)
class CellImpulseTrial:
    """Private active set for one drift, without history or publication.

    Rows use the start-geometry gradient (zero resultant and moment there).
    Every violated endpoint adds a measured-rate correction toward its
    start Jacobian, including a newly located witness. A moving witness
    must not keep adding zero-target rows already satisfied by the failed
    trial. Any positive target is explicit restoration and its signed work
    must be booked, never silently clipped.
    """

    guard: CellAdmissibility
    kernels: "RegnControlKernels"
    displacement: np.ndarray
    activity: np.ndarray
    inverse_mass: np.ndarray
    dt: float
    records: dict = field(default_factory=dict)
    _geometry: tuple = field(init=False, repr=False)
    _trial: np.ndarray = field(init=False, repr=False)
    pending: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        # One private drift transaction. Relumping/deletion or the next
        # step creates a new transaction, never a stale
        # membership/reference cache.
        self.displacement = np.array(self.displacement, dtype=float, copy=True)
        self.activity = np.array(self.activity, dtype=float, copy=True)
        self._trial = np.empty_like(self.displacement)
        groups = []
        for group in self.guard.groups:
            active = np.flatnonzero(self.activity[group.elements] > 0.0)
            vertices = group.vertices[active]
            reference = self.guard.reference[vertices]
            groups.append(
                CellImpulseGeometry(
                    group.elements[active],
                    vertices,
                    reference,
                    group.reference_coefficients[active],
                    group.scale[active],
                    group.witness or validity.cell_witness,
                    np.empty_like(reference),
                    None if group.reference_reserve is None else group.reference_reserve[active],
                )
            )
        self._geometry = tuple(groups)

    def _new_row_values(
        self,
        group: "CellImpulseGeometry",
        bad: npt.NDArray[np.int64],
        points: npt.NDArray[np.float64],
        q0: npt.NDArray[np.float64],
        q1: npt.NDArray[np.float64],
        gradients: npt.NDArray[np.float64],
        velocity: npt.NDArray[np.float64],
        nv: int,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
        """Compute fresh-row values; checks and records keep witness order.

        At most 4,096 rows use two temporary outputs, with 128 rows of at
        most eight nodes per product block. No geometry verdict is reused.
        Unsupported storage or callbacks keep the scalar calculations.
        """
        if (
            type(self) is not CellImpulseTrial
            or type(group) is not CellImpulseGeometry
            or type(self.guard) is not CellAdmissibility
            or type(self.records) is not dict
            or not 8 <= len(bad) <= 4096
            or len(self.records) > 4 * len(bad)
            or type(self.dt) not in (int, float, np.float64)
            or type(self.guard.min_ratio) not in (int, float, np.float64)
            or np.geterr() != dict(divide="warn", over="warn", under="ignore", invalid="warn")
            or not all(
                type(a) is np.ndarray and a.dtype == dtype and a.flags.c_contiguous
                for a, dtype in (
                    (group.vertices, np.int64),
                    (group.elements, np.int64),
                    (bad, np.int64),
                    (points, np.float64),
                    (q0, np.float64),
                    (q1, np.float64),
                    (gradients, np.float64),
                    (velocity, np.float64),
                    (self.inverse_mass, np.float64),
                )
            )
        ):
            return None
        if (
            group.vertices.ndim != 2
            or group.vertices.shape[1] not in (4, 6, 8)
            or group.elements.shape != (len(group.vertices),)
            or bad.ndim != 1
            or points.shape != (len(group.vertices), 3)
            or q0.shape != (len(bad),)
            or q1.shape != q0.shape
            or gradients.shape != (len(bad), group.vertices.shape[1], 3)
            or velocity.shape != (3 * nv,)
            or self.inverse_mass.shape != velocity.shape
        ):
            return None
        # Existing records may still execute the scalar path between new
        # rows. Their keys and numeric values must have no user callbacks.
        for key, row in self.records.items():
            if (
                type(key) is not tuple
                or len(key) != 4
                or type(key[0]) is not int
                or any(type(x) not in (float, np.float64) for x in key[1:])
                or type(row) is not tuple
                or len(row) != 4
                or any(type(x) not in (int, float, np.float64) for x in row[2:])
                or any(
                    type(a) is not np.ndarray or a.dtype != dtype
                    for a, dtype in zip(row[:2], (np.int64, np.float64))
                )
            ):
                return None
        rates, diagonals = np.empty(len(bad)), np.empty(len(bad))
        for first in range(0, len(bad), 128):
            last = min(first + 128, len(bad))
            vs = group.vertices[bad[first:last]]
            ga = gradients[first:last]
            if vs.min(initial=0) < 0 or vs.max(initial=0) >= nv:
                return None
            with np.errstate(all="ignore"):
                values = ga**2 * self.inverse_mass.reshape(3, nv).T[vs]
                diagonals[first:last] = values.reshape(last - first, -1).sum(axis=1)
                rates[first:last] = (
                    (ga[:, :, 0] * velocity[vs] + ga[:, :, 1] * velocity[vs + nv])
                    + ga[:, :, 2] * velocity[vs + 2 * nv]
                ).sum(axis=1)
            if (
                not np.isfinite(rates[first:last]).all()
                or not np.isfinite(diagonals[first:last]).all()
            ):
                return None
        return rates, diagonals

    def refresh(self, velocity: npt.NDArray[np.float64], *, defer_unknown: bool = False) -> bool:
        """Append or tighten proven rows and mark an uncertified endpoint.

        The coupled caller may defer UNKNOWN while other verified
        constraints make progress. It must recertify every cell before
        accepting a drift. Standalone calls retain the immediate UNKNOWN
        refusal.
        """
        self.pending = False
        nv = len(self.guard.reference)
        np.multiply(self.dt, velocity, out=self._trial)
        np.add(self.displacement, self._trial, out=self._trial)
        u0 = self.displacement.reshape(3, nv).T
        u1 = self._trial.reshape(3, nv).T
        changed = False
        for group in self._geometry:
            vertices, ref, end = group.vertices, group.reference, group.endpoint
            np.take(u1, vertices, axis=0, out=end)
            np.add(ref, end, out=end)
            # Always certify every active cell at the new endpoint. Only
            # fixed reference data is reused; no verdict or moving geometry
            # is cached.
            options = (
                {}
                if group.reference_reserve is None
                else {"reference_reserve": group.reference_reserve}
            )
            verdict, minima, points = group.witness(
                end,
                group.coefficients,
                group.scale,
                max_depth=self.guard.max_depth,
                min_ratio=self.guard.min_ratio,
                **options,
            )
            verdict = resolve_cell_unknowns(
                end,
                group.coefficients,
                group.scale,
                verdict,
                minima,
                max_depth=self.guard.max_depth,
                min_ratio=self.guard.min_ratio,
                exact_positive=getattr(self.kernels, "exact_cell_positive", None),
                **options,
            )
            if np.any(verdict == 0):
                if ref.shape[1] == 8:
                    negative_hex_point = getattr(self.kernels, "exact_negative_hex_point", None)
                    if negative_hex_point is None:
                        from imppy.fem import _exact_witness

                        negative_hex_point = _exact_witness.negative_hex_point
                    copied_witness = False
                    for j in np.flatnonzero(verdict == 0):
                        start = ref[j] + u0[vertices[j]]
                        point = negative_hex_point(
                            ref[j],
                            start,
                            end[j],
                            group.coefficients[j],
                            group.scale[j],
                            max_depth=self.guard.max_depth,
                            min_ratio=self.guard.min_ratio,
                            reference_reserve=None
                            if group.reference_reserve is None
                            else group.reference_reserve[j],
                        )
                        if point is None:
                            continue
                        at = np.asarray(point, dtype=float).reshape(1, 3)
                        q0, _ = self.kernels.cell_jacobians(ref[j : j + 1], start[None], at)
                        q1, _ = self.kernels.cell_jacobians(ref[j : j + 1], end[j : j + 1], at)
                        if (
                            np.isfinite(q0[0])
                            and np.isfinite(q1[0])
                            and q0[0] > self.guard.min_ratio
                            and q1[0] <= self.guard.min_ratio
                        ):
                            # Native observations remain immutable; only
                            # this private classification receives the
                            # point.
                            if not copied_witness:
                                verdict, points = (
                                    np.array(verdict, copy=True),
                                    np.array(points, copy=True),
                                )
                                copied_witness = True
                            verdict[j], points[j] = -1, point
                unknown = bool(np.any(verdict == 0))
                if unknown:
                    self.pending = True
                if unknown and not defer_unknown:
                    raise ValueError(
                        "DC_CELL_UNRESOLVED: whole-cell certificate exhausted; no physical witness"
                    )
            bad = np.flatnonzero(verdict == -1)
            if not len(bad):
                continue
            self.pending = True
            start = ref[bad] + u0[vertices[bad]]
            q0, gradients = self.kernels.cell_jacobians(ref[bad], start, points[bad])
            q1, _ = self.kernels.cell_jacobians(ref[bad], end[bad], points[bad])
            row_values = None
            row_first = None
            for k, j in enumerate(bad):
                if q0[k] <= self.guard.min_ratio or q1[k] > self.guard.min_ratio:
                    raise ValueError(
                        "DC_CELL_INVALID_VIOLATION_POINT: start inadmissible or direct "
                        "trial ratio not violated"
                    )
                element = int(group.elements[j])
                key = (element, *points[j])
                existing = key in self.records
                if existing:
                    vs, ga, diagonal, previous = self.records[key]
                else:
                    vs, ga, previous = vertices[j], gradients[k], 0.0
                    # Existing-only refreshes need neither preparation nor
                    # speculative diagonal work. Prepare one suffix at
                    # most.
                    if row_first is None:
                        row_first = k
                        if len(bad) - k >= 8:
                            try:
                                row_values = self._new_row_values(
                                    group,
                                    bad[k:],
                                    points,
                                    q0[k:],
                                    q1[k:],
                                    gradients[k:],
                                    velocity,
                                    nv,
                                )
                            except (MemoryError, ValueError, TypeError, IndexError):
                                row_values = None
                    diagonal = (
                        float(np.sum(ga**2 * self.inverse_mass.reshape(3, nv).T[vs]))
                        if row_values is None
                        else float(row_values[1][k - row_first])
                    )
                    if not isfinite(diagonal) or diagonal <= 0.0:
                        raise ValueError(
                            "DC_CELL_PINNED: no free positive-mass support for violating cell"
                        )
                # Frozen-start defect correction: request a rate increase
                # whose linearized endpoint recovers q0. The current row
                # can be slack, and a new material witness need not have a
                # negative rate even though its nonlinear endpoint is
                # inadmissible. Existing records retain their stored
                # gradient; the batch describes only the freshly evaluated
                # rows.
                rate = (
                    float(
                        (
                            ga[:, 0] * velocity[vs]
                            + ga[:, 1] * velocity[vs + nv]
                            + ga[:, 2] * velocity[vs + 2 * nv]
                        ).sum()
                    )
                    if existing or row_values is None or row_first is None
                    else float(row_values[0][k - row_first])
                )
                correction = float((q0[k] - q1[k]) / self.dt)
                target = max(previous, 0.0, rate + correction)
                if (
                    not isfinite(rate)
                    or not isfinite(correction)
                    or correction <= 0.0
                    or not np.isfinite(target)
                    or target <= rate
                ):
                    raise ValueError(
                        "DC_CELL_NO_PROGRESS: endpoint correction has no finite stronger rate"
                    )
                if not existing or target > previous:
                    self.records[key] = (vs, ga, diagonal, target)
                    changed = True
        return changed

    def rows(self) -> "tuple[PackedImpulseRows, npt.NDArray[np.int64]]":
        from imppy.regncontrol.kernels import PackedImpulseRows, pack_impulse_rows

        return (
            PackedImpulseRows(*pack_impulse_rows(list(self.records.values()))),
            np.array([key[0] for key in self.records], dtype=np.int64),
        )


@dataclass(slots=True)
class ImpulseProjection:
    rows: "PackedImpulseRows"
    multipliers: npt.NDArray[np.float64]
    # Local sweeps plus accepted sparse coarse outer iterations (and its
    # cold sweep), or matrix-free recovery directions. These are distinct
    # bounded units.
    sweeps: int = 0
    primal: float = 0.0
    complementarity: float = 0.0
    residual: float = 0.0
    failure: str | None = None
    cell_rows: int = 0
    passes: int = 0
    restoration: bool = False


def _start_workspace_bytes(
    row_count: int, support_slots: int, velocity_dofs: int, ranks: int
) -> int:
    """Return the optional-start reserve; paired duals add 64 bytes/row."""
    return 8 * (5 * row_count + 1 + 8 * support_slots) + 32 * velocity_dofs + 4096 * ranks


def _map_accepted_multipliers(
    previous: "_AcceptedHint",
    target: npt.NDArray[np.float64],
    base_count: int,
) -> npt.NDArray[np.float64] | None:
    """Return a private guess for the append-only base/witness contract."""
    values, old_target, old_base = previous
    old_count, count = len(values), len(target)
    if (
        values.dtype != np.float64
        or values.shape != (old_count,)
        or old_target.dtype != np.float64
        or old_target.shape != values.shape
        or target.dtype != np.float64
        or target.shape != (count,)
        or not old_target.flags.c_contiguous
        or not target.flags.c_contiguous
        or not 0 <= old_base <= old_count <= count
        or not old_base <= base_count <= count
        or old_count - old_base > count - base_count
        or not np.isfinite(values).all()
        or np.any(values < 0.0)
        or not np.array_equal(
            old_target[:old_base].view(np.uint64), target[:old_base].view(np.uint64)
        )
    ):
        return None
    result = np.zeros(count)
    result[:old_base] = values[:old_base]
    old_extra = old_count - old_base
    unchanged = old_target[old_base:].view(np.uint64) == target[
        base_count : base_count + old_extra
    ].view(np.uint64)
    np.copyto(result[base_count : base_count + old_extra], values[old_base:], where=unchanged)
    return result


def _standard_stretch_storage(base: "PackedImpulseRows", owners: npt.NDArray[np.int64]) -> bool:
    """Check whether retaining fixed CSR arrays keeps the packed layout."""
    from imppy.regncontrol.kernels import PackedImpulseRows

    arrays = (*base.arrays, owners)
    if (
        type(base) is not PackedImpulseRows
        or not all(type(value) is np.ndarray for value in arrays)
        or base.diagonal.ndim != 1
        or base.vertices.ndim != 1
    ):
        return False
    n, slots = len(base), len(base.vertices)
    layouts = (
        (base.offsets, np.int64, (n + 1,), (8,)),
        (base.vertices, np.int64, (slots,), (8,)),
        (base.gradients, np.float64, (slots, 3), (24, 8)),
        (base.diagonal, np.float64, (n,), (8,)),
        (base.target, np.float64, (n,), (8,)),
        (owners, np.int64, (n,), (8,)),
    )
    return bool(
        n > 0
        and slots > 0
        and all(
            value.dtype == dtype
            and value.shape == shape
            and value.strides == strides
            and value.flags.writeable
            and value.flags.aligned
            for value, dtype, shape, strides in layouts
        )
        and base.offsets[0] == 0
        and base.offsets[-1] == slots
        and np.all(base.offsets[1:] > base.offsets[:-1])
        and not any(
            np.may_share_memory(value, other)
            for i, value in enumerate(arrays)
            for other in arrays[i + 1 :]
        )
    )


def _merge_stretch_rows(
    base: "PackedImpulseRows",
    owners: npt.NDArray[np.int64],
    more: "_RowBlock",
    more_owners: "_Owners",
) -> "tuple[PackedImpulseRows, npt.NDArray[np.int64], bool]":
    """Append exact new rows; keep standard fixed storage if none added.

    Unusual storage and custom iterables keep the original normalization
    path. The caller owns collective failure agreement and the operator's
    lifetime.
    """
    from imppy.regncontrol.kernels import PackedImpulseRows, pack_impulse_rows

    ordinary_rows = type(more) in (list, tuple) or (
        type(more) is PackedImpulseRows
        and type(more.diagonal) is np.ndarray
        and more.diagonal.ndim == 1
    )
    ordinary_owners = type(more_owners) in (list, tuple) or (
        type(more_owners) is np.ndarray and more_owners.ndim == 1
    )
    ordinary = ordinary_rows and ordinary_owners
    # zip fetches the first row even if owners is empty; preserve its
    # errors.
    if ordinary and len(more) == 0 and _standard_stretch_storage(base, owners):
        return base, owners, False

    records = list(base)
    keys = {(tuple(vs), ga.tobytes(), target) for vs, ga, _, target in records}
    added = []
    for row, owner in zip(more, more_owners):
        vs, ga, _, target = row
        key = (tuple(vs), ga.tobytes(), target)
        if key not in keys:
            keys.add(key)
            records.append(row)
            added.append(owner)
    if not added and ordinary and _standard_stretch_storage(base, owners):
        return base, owners, False
    return (
        PackedImpulseRows(*pack_impulse_rows(records)),
        np.r_[owners, np.asarray(added, dtype=np.int64)],
        bool(added),
    )


@dataclass(slots=True)
class _ProjectionState:
    """Inputs and optional starts shared across successive fixed row sets.

    The initial velocity is the immutable objective. Only these two slots
    own the predecessor buffers, so a failed admission can release them
    before retrying with fewer hints.
    """

    velocity: "_Floats"
    initial: "_Floats"
    inverse_mass: "_Floats"
    cfg: "Config"
    kernels: "RegnControlKernels"
    parallel: "DistributedRegnControl | None"
    cell_trial: CellImpulseTrial | None
    previous_velocity: "_Floats | None" = None
    mapped_lam: "_Floats | None" = None

    def prepare_start(
        self,
        base: "PackedImpulseRows",
        rows: "PackedImpulseRows",
        hint: "_AcceptedHint | None",
        row_verdict: "_Floats",
    ) -> None:
        """Map an accepted start before resetting the trial velocity.

        A missing primal or dual sets the corresponding preflight flag.
        Other ranks must still try their own allocations before agreement.
        """
        from imppy.regncontrol.coarse_impulse import _MAX_BYTES

        count = len(rows)
        size = int(self.parallel.comm.size) if self.parallel is not None else 1
        estimate = _start_workspace_bytes(count, len(rows.vertices), len(self.velocity), size)
        if estimate > _MAX_BYTES:
            row_verdict[2] = 1.0
        else:
            try:
                if self.previous_velocity is None:
                    self.previous_velocity = np.empty_like(self.velocity)
                np.copyto(self.previous_velocity, self.velocity)
            except MemoryError:
                self.previous_velocity = None
                row_verdict[2] = 1.0
        self.mapped_lam = None
        # Attempt local mapping even after a primal allocation miss.
        if hint is not None:
            if estimate + 64 * count > _MAX_BYTES:
                row_verdict[3] = 1.0
            else:
                try:
                    self.mapped_lam = _map_accepted_multipliers(hint, rows.target, len(base))
                    row_verdict[3] = float(self.mapped_lam is None)
                except MemoryError:
                    row_verdict[3] = 1.0

    def snapshot_start(
        self, base: "PackedImpulseRows", result: ImpulseProjection, recovery_available: bool
    ) -> "_AcceptedHint | None":
        """Borrow accepted multipliers and copy the current targets."""
        parallel = self.parallel
        if (
            type(self.cell_trial) is not CellImpulseTrial
            or self.kernels.name != "cpp"
            or parallel is None
            or int(parallel.comm.size) <= 1
            or not recovery_available
        ):
            return None
        from imppy.regncontrol.coarse_impulse import _MAX_BYTES

        callback = getattr(self.kernels, "coarse_projection", None)
        if not callable(getattr(callback, "with_dual", None)):
            return None
        rows = result.rows
        count, slots, size = len(rows), len(rows.vertices), int(parallel.comm.size)
        if _start_workspace_bytes(count, slots, len(self.velocity), size) + 64 * count > _MAX_BYTES:
            return None
        try:
            return result.multipliers, np.array(rows.target, dtype=np.float64, copy=True), len(base)
        except MemoryError:
            return None


class _FixedRows:
    """A single operator, its mutable multipliers and short-lived scratch.

    Each adaptive pass creates one instance and drops it before the
    endpoint certificate. No workspace or colour plan survives a change
    of rows.
    """

    def __init__(
        self,
        state: _ProjectionState,
        packed: "_Packed",
        lam: "_Floats",
        row_owners: "_Indices",
        *,
        base: "PackedImpulseRows",
        extra: "PackedImpulseRows",
        atol_phi: "_Floats",
        atol_lam: "_Floats",
    ) -> None:
        from imppy.mpi.execution import is_bounded_coarse_service
        from imppy.regncontrol.distributed import impulse_phase

        self.state, self.packed, self.lam = state, packed, lam
        self.row_owners, self.base, self.extra = row_owners, base, extra
        self.atol_phi, self.atol_lam = atol_phi, atol_lam
        parallel, kernels = state.parallel, state.kernels
        inverse_mass = state.inverse_mass
        self.groups = [range(len(lam))] if parallel is None else parallel.groups(row_owners)
        self.budget = state.cfg.solvers.pgs_dc_max_sweeps
        with impulse_phase(parallel, "DC solve workspace", max_count=4) as unavailable:
            workspace: PreparedImpulse | None = (
                kernels.prepare_impulse(
                    packed,
                    inverse_mass,
                    row_owners,
                    len(base),
                    self.groups,
                    atol_lam,
                    atol_phi,
                    state.cfg.solvers.pgs_rtol,
                )
                if kernels.prepare_impulse is not None
                else None
            )
            prepare_pairs = getattr(kernels, "prepare_impulse_pairs", None)
            self.pair_sweep: Callable[[_Floats, _Floats], object] | None = (
                prepare_pairs(
                    kernels,
                    packed,
                    self.groups[0],
                    row_owners,
                    len(base),
                    inverse_mass,
                    len(state.velocity) // 3,
                )
                if workspace is None
                and parallel is None
                and len(extra)
                and self.budget > 1
                and prepare_pairs is not None
                else None
            )
            self.sweep_rows: Callable[..., None] | None = None
            self.before = np.empty_like(state.velocity) if parallel is not None else None
            # Piggyback availability on the existing workspace failure
            # agreement. Empty ranks participate in the same order.
            unavailable[0] = float(
                self.budget <= 1
                or kernels.name != "cpp"
                or parallel is None
                or int(parallel.comm.size) <= 1
                or workspace is None
                or not callable(getattr(kernels, "coarse_projection", None))
                or getattr(parallel, "coarse_identity", None) is None
            )
            unavailable[1] = float(
                getattr(
                    getattr(kernels, "coarse_projection", None), "accepts_optimizer_starts", True
                )
                is not False
            )
            colour_prepare = getattr(parallel, "prepare_colour_transport", None)
            colour_plan: ColourSweep | None = (
                colour_prepare(packed, row_owners, self.groups, workspace, kernels.prepare_impulse)
                if callable(colour_prepare)
                else None
            )
            unavailable[2] = float(colour_plan is None)
            # This is a structural dispatch guard, not a row-count or
            # tolerance threshold. Keep the cheap single-group sweep, all
            # generic callbacks and custom trial semantics. One
            # unsupported/one-group rank selects the fallback route for
            # all.
            unavailable[3] = float(
                type(state.cell_trial) is not CellImpulseTrial
                or not is_bounded_coarse_service(getattr(kernels, "coarse_projection", None))
                or len(self.groups) <= 1
            )
        self.workspace = workspace
        self.colour_plan = None if unavailable[2] else colour_plan
        # The immutable native cold-backend capability shares existing
        # availability agreement. One generic/start-aware callback on
        # any rank preserves the prior start preparation everywhere.
        self.recovery_available = not unavailable[0]
        self.direct_start = self.recovery_available and not unavailable[3]
        self.cold_recovery = not bool(unavailable[0] or unavailable[1])

    def _sweep(self, label: str, relaxation: float | None = None) -> None:
        """Publish each colour. Recovery reads relaxation per colour."""
        from imppy.regncontrol.distributed import impulse_phase

        state, lam = self.state, self.lam
        velocity, parallel, kernels = state.velocity, state.parallel, state.kernels
        before, plan = self.before, self.colour_plan
        for group_index, group in enumerate(self.groups):
            with impulse_phase(parallel, label):
                if before is not None:
                    np.copyto(before, velocity)
                factor = state.cfg.solvers.pgs_dc_relaxation if relaxation is None else relaxation
                if self.workspace is not None:
                    self.workspace.sweep(group_index, velocity, lam, factor)
                else:
                    if self.sweep_rows is None:
                        kernels.impulse_sweep(
                            self.packed, group, velocity, state.inverse_mass, lam, factor
                        )
                    else:
                        self.sweep_rows(velocity=velocity, lam=lam, relaxation=factor)
                    if len(self.extra):
                        if self.pair_sweep is None:
                            kernels.impulse_pair_sweep(
                                self.packed,
                                group,
                                self.row_owners,
                                len(self.base),
                                velocity,
                                state.inverse_mass,
                                lam,
                            )
                        else:
                            self.pair_sweep(velocity, lam)
                if plan is not None and before is not None:
                    plan.prepare(group_index, velocity, before)
            if parallel is not None and before is not None:
                if plan is None:
                    parallel.finish_colour(velocity, before)
                else:
                    plan.finish(group_index, velocity, before)

    def _check(self) -> "_Check":
        """Evaluate the original rows inside the caller's agreement."""
        if self.workspace is not None:
            return self.workspace.check(self.state.velocity, self.lam)
        check: _Check = self.state.kernels.impulse_check(
            self.packed,
            self.state.velocity,
            self.lam,
            self.atol_lam,
            self.atol_phi,
            self.state.cfg.solvers.pgs_rtol,
        )
        return check

    def _coarse_proposal(
        self,
        *,
        iteration: int,
        paired: bool,
        solve_coarse: Callable[..., object] | None,
        labels_fill: Callable[..., object] | None,
        csr_fill: Callable[..., object] | None,
    ) -> "ProjectionResult":
        """Retry admission failures, releasing starts in order."""
        from imppy.regncontrol.distributed import impulse_phase

        state = self.state
        with impulse_phase(state.parallel, "DC coarse solve import"):
            from imppy.regncontrol.coarse_impulse import _COLD_REQUIRED, try_projection

            def propose(
                *,
                previous_velocity: "_Floats | None" = None,
                current_iterate: "tuple[_Floats, _Floats] | None" = None,
            ) -> "ProjectionResult":
                # Never capture the starting arrays. A retry releases them.
                return try_projection(
                    self.packed,
                    state.initial,
                    state.inverse_mass,
                    workspace=self.workspace,
                    parallel=state.parallel,
                    solve_coarse=solve_coarse,
                    atol_lam=self.atol_lam,
                    atol_phi=self.atol_phi,
                    rtol=state.cfg.solvers.pgs_rtol,
                    budget=self.budget,
                    previous_velocity=previous_velocity,
                    current_iterate=current_iterate,
                    labels_fill=labels_fill,
                    csr_fill=csr_fill,
                )

        # A proposed pair is private until its original-row KKT passes.
        if not paired:
            state.mapped_lam = None
            current_pair = None
        elif iteration == 0:
            current_pair = (state.velocity, self.lam)
        else:
            assert state.previous_velocity is not None and state.mapped_lam is not None
            current_pair = (state.previous_velocity, state.mapped_lam)
        later_pair = current_pair is not None and iteration > 0
        coarse = propose(previous_velocity=state.previous_velocity, current_iterate=current_pair)
        if coarse is _COLD_REQUIRED and later_pair:
            # Release the new dual buffer before primal-only admission.
            state.mapped_lam = current_pair = None
            coarse = propose(previous_velocity=state.previous_velocity)
        if coarse is _COLD_REQUIRED:
            # Drop both optional buffers before the original cold entrance.
            # No worker or completed component may be retried.
            state.previous_velocity = None
            state.mapped_lam = current_pair = None
            coarse = propose()
        state.mapped_lam = current_pair = None
        return coarse

    def _recover(self, iteration: int) -> "_SolveResult":
        """Run one bounded recovery of the fixed operator from v*."""
        from imppy.regncontrol.distributed import impulse_phase

        state, lam = self.state, self.lam
        parallel, kernels, velocity = state.parallel, state.kernels, state.velocity
        recovery_accepted = False
        # All ranks agreed on capabilities and optional starts.
        direct = (
            iteration > 0
            and self.direct_start
            and state.previous_velocity is not None
            and state.mapped_lam is not None
        )
        with impulse_phase(parallel, "DC coupled recovery reset"):
            velocity[:] = state.initial
            lam.fill(0.0)
        cold_used = int(not direct)
        if not direct:
            self._sweep("DC recovery colour update")
        with impulse_phase(parallel, "DC recovery check", max_count=3) as verdict:
            check: _Check | list[bool | float] | None = None
            if direct:
                verdict[0] = 1.0
            else:
                check = self._check()
                verdict[0] = float(not check[0])
            solve_coarse = getattr(kernels, "coarse_projection", None)
            labels_fill = getattr(kernels, "coarse_labels", None)
            csr_fill = getattr(kernels, "coarse_csr_fill", None)
            # Optional native capability must agree even for a
            # custom bundle: every rank enters or skips recovery.
            verdict[1] = float(solve_coarse is None)
            # First-QP cold SOR and genuine accepted-predecessor
            # guesses are distinct starts. Neither changes the
            # immutable objective v*. Discover optional methods inside
            # the existing failure agreement; one absent method
            # (including on an empty rank) downgrades all.
            paired_start = not self.cold_recovery and (
                (iteration == 0 and self.recovery_available)
                or (
                    iteration > 0
                    and state.mapped_lam is not None
                    and state.previous_velocity is not None
                )
            )
            solve_dual = getattr(solve_coarse, "with_dual", None) if paired_start else None
            verdict[2] = float(not paired_start or not callable(solve_dual))
        converged, coupled_used = not bool(verdict[0]), cold_used
        primal, comp, residual = (0.0, 0.0, 0.0) if check is None else check[1:]
        if not converged:
            coarse = None
            coarse_visits = 0
            if not verdict[1]:
                coarse = self._coarse_proposal(
                    iteration=iteration,
                    paired=not verdict[2],
                    solve_coarse=solve_coarse,
                    labels_fill=labels_fill,
                    csr_fill=csr_fill,
                )
            if coarse is not None:
                with impulse_phase(parallel, "DC coarse private original iterate"):
                    if not isinstance(coarse, tuple):
                        raise RuntimeError("cold projection requested a second cold retry")
                    candidate, values, check, coarse_visits = coarse
                    np.copyto(velocity, candidate)
                    np.copyto(lam, values)
                    converged, coupled_used = bool(check[0]), cold_used + coarse_visits
                    recovery_accepted = converged
                    _, primal, comp, residual = check
                # Refinement needs only the copied matching pair;
                # release returned nodal buffers before its workspace.
                coarse = None
                del candidate, values
            elif direct:
                # An optional proposal did not provide a matching
                # iterate. Restore the original cold entrance before
                # refinement. Do not call the proposer again: None may
                # follow a completed bounded optimizer; only
                # _COLD_REQUIRED is a pre-solve retry.
                self._sweep("DC recovery colour update")
                cold_used = coupled_used = 1
                with impulse_phase(parallel, "DC recovery fallback check", max_count=1) as verdict:
                    assert self.workspace is not None  # Required for direct recovery.
                    check = self.workspace.check(velocity, lam)
                    verdict[0] = float(not check[0])
                converged = not bool(verdict[0])
                _, primal, comp, residual = check
            if not converged:
                with impulse_phase(parallel, "DC global solve import"):
                    from imppy.regncontrol.global_impulse import refine_projection

                    if check is None:
                        raise RuntimeError("refinement needs the original row check")
                converged, refine_used, primal, comp, residual = refine_projection(
                    self.packed,
                    velocity,
                    state.inverse_mass,
                    lam,
                    workspace=self.workspace,
                    kernels=kernels,
                    atol_lam=self.atol_lam,
                    atol_phi=self.atol_phi,
                    rtol=state.cfg.solvers.pgs_rtol,
                    parallel=parallel,
                    budget=self.budget,
                    previous_check=check,
                )
                # The refiner retains its original one-unit first-stage
                # reservation, hence no extra search direction is
                # admitted. Report that unit only when the cold sweep
                # actually ran.
                coupled_used = coarse_visits + refine_used - 1 + cold_used
                # The refiner passed the same GLOBAL original-row KKT.
                # Reuse only on the already agreed supported native MPI
                # route.
                recovery_accepted = bool(converged and self.recovery_available)
        state.mapped_lam = None
        return converged, coupled_used, primal, comp, residual, recovery_accepted

    def _solve_local(self) -> "tuple[bool, int, float, float, float]":
        """Run the bounded local stage, including its cold restart."""
        from imppy.regncontrol.distributed import impulse_phase

        state, lam, budget = self.state, self.lam, self.budget
        velocity, inverse_mass = state.velocity, state.inverse_mass
        parallel, kernels, workspace = state.parallel, state.kernels, self.workspace
        patch_owners = None
        relaxation = state.cfg.solvers.pgs_dc_relaxation
        converged = False
        for sweep in range(budget):
            # Relaxation is an accelerator, not a different QP.
            # Nearly parallel rows can trap its initial active set.
            # Reserve half the bounded budget for a cold baseline
            # solve; a warm switch retains that spurious multiplier.
            # Config/loop index are uniform, including empty ranks.
            if budget >= 2 and sweep == budget // 2 and relaxation != 1.0:
                velocity[:] = state.initial
                lam.fill(0.0)
                relaxation = 1.0
            self._sweep("DC colour update", relaxation)
            # Both stretch-only and whole-cell impulse solves can use
            # the shared-support pair fallback after half the local
            # budget.
            if budget >= 2 and sweep >= budget // 2:
                if parallel is None:
                    if workspace is not None:
                        workspace.patch(velocity, lam)
                    else:
                        kernels.impulse_patch_sweep(self.packed, velocity, inverse_mass, lam)
                else:
                    if patch_owners is None:
                        patch_owners = parallel.patch_owners(len(lam))
                    parallel.patch_sweep(
                        self.packed,
                        velocity,
                        inverse_mass,
                        lam,
                        kernels,
                        workspace=workspace,
                        owners=patch_owners,
                        before=self.before,
                    )
            # Failure and nonconvergence share the existing MAX
            # boundary; no worker may escape into terminal reduction
            # while peers enter another colour publication.
            with impulse_phase(parallel, "DC solve check", max_count=1) as verdict:
                ok, primal, comp, residual = self._check()
                verdict[0] = float(not ok)
            if not verdict[0]:
                converged = True
                break
            # One-sweep successes need no cached supports. Repeated
            # serial sweeps may share maps only within this fixed set.
            if sweep == 0 and budget > 1 and workspace is None and parallel is None:
                prepare_sweep = getattr(kernels, "prepare_impulse_sweep", None)
                if prepare_sweep is not None:
                    self.sweep_rows = prepare_sweep(
                        kernels, self.packed, self.groups[0], inverse_mass, velocity, lam
                    )
        return converged, sweep + 1, primal, comp, residual

    def solve(self, *, iteration: int, prefer_recovery: bool) -> "tuple[_SolveResult, bool, bool]":
        """Schedule local and recovery stages at most once each.

        The two final flags control availability and cold starts on the
        next expanded set. A failed early recovery restores the complete
        initial velocity before local sweeps.
        """
        from imppy.regncontrol.distributed import impulse_phase

        recovery_accepted = False
        converged = False
        used = 0
        recovery_first = prefer_recovery or (iteration == 0 and self.recovery_available)
        if recovery_first:
            converged, used, primal, comp, residual, recovery_accepted = self._recover(iteration)
        if not converged:
            if recovery_first:
                with impulse_phase(self.state.parallel, "DC early recovery local reset"):
                    self.state.velocity[:] = self.state.initial
                    self.lam.fill(0.0)
            converged, local_used, primal, comp, residual = self._solve_local()
            used += local_used
            if not converged and self.budget > 1 and not recovery_first:
                converged, recovery_used, primal, comp, residual, recovery_accepted = self._recover(
                    iteration
                )
                used += recovery_used
        return (
            (converged, used, primal, comp, residual, recovery_accepted),
            self.recovery_available,
            self.cold_recovery,
        )


def project_impulses(
    velocity: npt.NDArray[np.float64],
    inverse_mass: npt.ArrayLike,
    rows: "_RowBlock",
    row_elements: "_Owners",
    *,
    dt: float,
    cfg: "Config",
    kernels: "RegnControlKernels",
    parallel: "DistributedRegnControl | None" = None,
    cell_trial: "CellImpulseTrial | None" = None,
    rebuild: "Callable[[_Floats], tuple[_RowBlock, _Owners]] | None" = None,
) -> "ImpulseProjection":
    """Project in the mass metric; re-solve expanded sets from the same v*.

    Every colour publishes its partial nodal increment. All ranks take the
    same outer/sweep branches, including ranks owning no rows. Endpoint
    certificate failure is never turned into acceptance by this routine.
    Supported native distributed solves try cold/coarse recovery first; all
    other initial solves keep their local stage first. Globally checked
    coarse or supported native MPI refinement can reorder later expanded
    QPs within this call. A genuine native successor with an admitted
    accepted pair can skip its discarded cold sweep when the colour
    traversal is not a single group. Single-group and optional/custom
    routes retain that local fast path. Ordinary bounded recovery failure
    still gets the complete local stage from the same v*.

    Return an ImpulseProjection containing rows, multipliers, residuals and
    an optional failure string. Success leaves velocity corrected in place;
    a returned failure restores its pre-solve values. External work/history
    publication and any wider step rollback remain with the caller.
    """
    from imppy.regncontrol.distributed import impulse_phase
    from imppy.regncontrol.kernels import PackedImpulseRows, pack_impulse_rows

    def agreed(flag: bool) -> bool:
        return parallel.agree(flag) if parallel is not None else bool(flag)

    with impulse_phase(parallel, "DC fixed operator storage admission"):
        if (
            not isinstance(velocity, np.ndarray)
            or velocity.dtype != np.float64
            or velocity.ndim != 1
            or velocity.size % 3
            or not velocity.flags.c_contiguous
            or not velocity.flags.aligned
            or not velocity.flags.writeable
        ):
            raise ValueError("DC velocity requires writable aligned C-order float64 storage")
        # These are immutable solve inputs, including after a prepared
        # native operator has copied them: the host still reads mass/rows
        # on retries and when returning restoration metadata. Reject their
        # ORIGINAL storage before index coercion or any mutable velocity
        # publication.
        inverse_mass = np.asarray(inverse_mass)
        raw_owners = np.asarray(row_elements)
        for value in (inverse_mass, raw_owners):
            if np.may_share_memory(velocity, value):
                raise ValueError("DC velocity must not overlap fixed operator inputs")
        base = PackedImpulseRows(*pack_impulse_rows(rows))
        # Constant-time byte bounds are exact for ordinary contiguous
        # fields. Ambiguous strided overlap is conservatively refused, not
        # searched.
        if any(np.may_share_memory(velocity, value) for value in base.arrays):
            raise ValueError("DC velocity must not overlap fixed operator inputs")
        owners = np.asarray(raw_owners, dtype=np.int64)
        initial = velocity.copy()
        result = ImpulseProjection(base, np.zeros(len(base)))
        state = _ProjectionState(
            velocity, initial, inverse_mass, cfg, kernels, parallel, cell_trial
        )
    maximum = cfg.solvers.dc_cell_max_passes if cell_trial is not None else 1
    prefer_recovery = False
    cold_recovery = False
    accepted_hint: _AcceptedHint | None = None

    try:
        for iteration in range(maximum):
            result.passes = iteration + 1
            with impulse_phase(parallel, "DC coupled row preflight", max_count=4) as row_verdict:
                extra, extra_owners = (
                    cell_trial.rows()
                    if cell_trial is not None
                    else (PackedImpulseRows.concatenate([]), np.empty(0, dtype=np.int64))
                )
                # Rebuilt and freshly adaptive Packed rows are also
                # ORIGINAL fixed inputs; concatenation may otherwise hide
                # their alias.
                if any(
                    np.may_share_memory(velocity, value)
                    for block in (base, extra)
                    for value in block.arrays
                ):
                    raise ValueError("DC velocity must not overlap fixed operator inputs")
                result.rows = PackedImpulseRows.concatenate([base, extra])
                row_owners = np.concatenate([owners, extra_owners])
                packed = result.rows.arrays
                # Separate dimensionless increment tolerances for stretch
                # and determinant ratio; the row rates share units, not
                # policy.
                good, ap, al = kernels.impulse_preflight(
                    base.arrays,
                    initial,
                    dt,
                    cfg.solvers.pgs_dc_stretch_atol,
                    cfg.solvers.pgs_fe_factor,
                    cfg.solvers.pgs_dbl_eps,
                )
                if len(extra):
                    ok, cp, cl = kernels.impulse_preflight(
                        extra.arrays,
                        initial,
                        dt,
                        cfg.solvers.pgs_dc_jacobian_atol,
                        cfg.solvers.pgs_fe_factor,
                        cfg.solvers.pgs_dbl_eps,
                    )
                    good = good and ok
                    ap, al = np.r_[ap, cp], np.r_[al, cl]
                # Copy the optional predecessor before the trial reset.
                if prefer_recovery and not cold_recovery:
                    state.prepare_start(base, result.rows, accepted_hint, row_verdict)
                else:
                    state.previous_velocity = state.mapped_lam = None
                accepted_hint = None
                row_verdict[:2] = float(not good), float(len(result.rows) > 0)
            if row_verdict[2]:
                # One missing primal restores the cold route everywhere.
                state.previous_velocity = None
            if row_verdict[2] or row_verdict[3]:
                state.mapped_lam = None
            if row_verdict[0]:
                result.failure = "DC_INVALID_OPERATOR"
                break
            velocity[:] = initial
            lam = np.zeros(len(result.rows))
            result.multipliers = lam
            any_rows = bool(row_verdict[1])
            recovery_accepted = False
            if any_rows:
                # Never retain a workspace across the endpoint refresh.
                solve_result, recovery_available, cold_recovery = _FixedRows(
                    state, packed, lam, row_owners, base=base, extra=extra, atol_phi=ap, atol_lam=al
                ).solve(iteration=iteration, prefer_recovery=prefer_recovery)
                converged, used, primal, comp, residual, recovery_accepted = solve_result
                # Stages run at most once; retain the existing mixed work
                # units.
                result.sweeps = max(result.sweeps, used)
                result.primal = max(result.primal, primal)
                result.complementarity = max(result.complementarity, comp)
                result.residual = max(result.residual, residual)
                if not converged:
                    result.failure = "DC_PGS_NONCONVERGED"
                    break
            # Only GLOBAL original-KKT recovery acceptance carries a hint.
            # It borrows accepted lam and owns a target copy until the next
            # mapping; cold/local successes still clear it within this
            # call.
            prefer_recovery = recovery_accepted
            if cell_trial is None:
                break
            changed = False
            with impulse_phase(
                parallel, "DC whole-cell corrected trial", max_count=3
            ) as cell_verdict:
                accepted_hint = None  # Release the superseded snapshot first.
                if recovery_accepted and not cold_recovery:
                    accepted_hint = state.snapshot_start(base, result, recovery_available)
                if accepted_hint is None:
                    cell_verdict[2] = 1.0
                changed = cell_trial.refresh(velocity, defer_unknown=True)
                cell_verdict[0] = float(len(cell_trial.records) > 0)
                cell_verdict[1] = float(cell_trial.pending)
                # Additional rows can re-violate a stretch row omitted by
                # the initial predictive screen. Re-screen against the
                # final v, from immutable pre-step histories, not newly
                # advanced ones.
            if cell_verdict[2]:
                accepted_hint = None
            active_cells = bool(cell_verdict[0])
            if active_cells and rebuild is not None:
                with impulse_phase(parallel, "DC corrective stretch screen"):
                    more, more_owners = rebuild(velocity)
                    base, owners, appended = _merge_stretch_rows(base, owners, more, more_owners)
                    if appended:
                        changed = True
            if not agreed(changed):
                if cell_verdict[1]:
                    result.failure = (
                        "DC_CELL_NO_PROGRESS: endpoint not certified; no new constraint"
                    )
                break
        else:
            result.failure = "DC_CELL_NONCONVERGED"
    except Exception as exc:
        stage = "DC_CELL_FAILURE" if cell_trial is not None else "DC_SOLVE_FAILURE"
        result.failure = f"{stage}: {exc}"
    accepted_hint = state.mapped_lam = None
    if parallel is not None:
        result.primal, result.complementarity, result.residual = parallel.maximum(
            np.array([result.primal, result.complementarity, result.residual])
        )
    if cell_trial is not None:
        result.cell_rows = len(cell_trial.records)
    result.restoration = bool(np.any(result.rows.target > 0.0))
    if result.failure is not None:
        velocity[:] = initial
    return result
