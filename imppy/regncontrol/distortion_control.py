"""Distortion barriers, velocity projection, optional corner-force penalty.

DistortionConfig selects dc_mode:
  force   GP singular-stretch log-barrier stress (update_dc_fields);
  impulse mass-metric velocity projection with GP/corner stretch rows and
          optional whole-cell endpoint constraints (apply_dc_impulse);
  off     neither DC channel.

The distortion.corner_force switch enables a corner-to-plane force penalty.
In impulse mode this supplements the velocity projection. GP force control
is a separate path and cannot be combined with the corner-force penalty.

Data records hold derived geometry, live fields and histories.
Configuration remains in Config, rank-local kernels in the selected bundle,
and shared-node assembly/evidence in the distributed coordinator. See
docs/imppy/theory.md, Distortion control, for the barrier and corner laws;
docs/imppy/configuration_reference.md lists their configuration and
admissibility limits.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TextIO

import numpy as np
import numpy.typing as npt

from imppy.fem.fields import as_array
from imppy.regncontrol.body_policy import dc_body_mask, dc_masks, selected_activity

if TYPE_CHECKING:
    from types import SimpleNamespace

    from imppy.config import Config
    from imppy.constitutive.energy import EnergyTransfers
    from imppy.fem.admissibility import CellAdmissibility
    from imppy.fem.cells import CellActivity
    from imppy.fem.fields import ArrayField, ArrayVector, NodalField
    from imppy.fem.gauss_points import GpSvd
    from imppy.regncontrol.distributed import DistributedRegnControl
    from imppy.regncontrol.kernels import PackedImpulseRows, RegnControlKernels
    from imppy.reporting.runtime import MomentumAccount


# -------------------------------------------------------------------------
# Derived geometry and live state for CORNER_FORCE and singular-stretch DC.
# -------------------------------------------------------------------------
class CornerForcePairCache:
    """Activity-selected pair tables, rebuilt when the active pairs change.

    Validated against the activity on every call by a Boolean comparison:
    no writer of the activity field has to signal a change, and under MPI
    every rank validates its own local table with no collective. The
    arithmetic downstream is unchanged.
    """

    __slots__ = ("Ke", "L0", "columns", "flat", "ii", "pattern", "sref", "vertices")

    def __init__(self) -> None:
        self.pattern: npt.NDArray[np.bool_] | None = None

    def select(self, pairs: "CornerForcePairs", activity: npt.ArrayLike) -> "CornerForcePairCache":
        pattern = np.asarray(activity) > 0.0
        if (
            self.pattern is None
            or pattern.shape != self.pattern.shape
            or not np.array_equal(pattern, self.pattern)
        ):
            ii = np.flatnonzero(pattern)
            vertices = np.column_stack((pairs.va[ii], pairs.vb[ii], pairs.vd[ii], pairs.ve[ii]))
            self.pattern, self.ii, self.vertices = pattern, ii, vertices
            self.flat = vertices.ravel()  # pair-major: coords.take(flat).reshape(-1, 4, 3)
            self.columns = vertices.T.ravel()  # column-major: the inactive-row scatter order
            self.sref, self.L0 = pairs.sref[ii], pairs.L0[ii]
            self.Ke = None if pairs.Ke is None else pairs.Ke[ii]
        return self


@dataclass(frozen=True, slots=True)
class CornerForcePairs:
    """Force-level barrier node quadruples and their reference state.

    Built once, only when distortion.corner_force is set, and frozen: the
    pair list is a property of the undeformed mesh. What changes each step
    is the geometry evaluated at those nodes, not which nodes are paired.

    Each entry relates corner `a` to the plane through its three
    edge-adjacent neighbours `b`, `d`, `e` in the same element. This plane
    need not be a mesh boundary face. Parallel arrays rather than a list of
    records because every consumer is vectorised over all pairs at once.
    """

    pel: npt.NDArray[np.int64]  # parent element of each pair
    va: npt.NDArray[np.int64]  # the corner node
    vb: npt.NDArray[np.int64]  # the three edge-adjacent neighbours spanning the
    vd: npt.NDArray[np.int64]  # corner's nonconvexity plane
    ve: npt.NDArray[np.int64]
    L0: npt.NDArray[np.float64]  # reference length scale per pair [m]
    sref: npt.NDArray[np.float64]  # reference orientation sign; the barrier measures against it
    Ke: npt.NDArray[np.float64]  # per-pair element stiffness, for the Gershgorin bound


@dataclass(frozen=True, slots=True)
class DistortionReferenceTables:
    """Reference shape gradients, connectivity and body labels.

    Built once, under `enable_dc_impulse or corner_force or dt_composite`
    -- these channels read it, which is why it is not gated on dc_mode
    alone. Frozen for the same reason as CornerForcePairs: the tables
    describe the UNDEFORMED mesh, and what moves each step is the
    deformation evaluated on them.
    """

    gradN: npt.NDArray[np.float64]  # reference shape gradients at integration points [1/m]
    corner_gradN: (
        npt.NDArray[np.float64] | None
    )  # reference shape gradients at element corners [1/m]
    elverts: npt.NDArray[np.int64]  # vertex ids per element, padded to maxn
    nvert: npt.NDArray[np.int64]  # true vertex count per element
    corner_counts: npt.NDArray[np.int64] | None  # true corner count per element, excluding padding
    gp2el: npt.NDArray[np.int64]  # Gauss point -> parent element
    cell_body_labels: (
        npt.NDArray[np.int32] | None
    )  # target family = 0, projectile family = 1; not card IDs
    maxn: int  # padding width of elverts
    # immutable optional element/point body-mask cache
    body_selection: tuple[str, bool, npt.NDArray[np.bool_], npt.NDArray[np.bool_]] | None = None


@dataclass(frozen=True, slots=True)
class DistortionControlState:
    """Distortion impulse history and singular-stretch barrier accounts.

    FROZEN CONTAINER, mutable contents -- the same contract as
    ContactState. Every field is a one-item mutable holder or a dict
    written in place, so the set of channels is fixed while what they hold
    evolves.

    point_stretch_prev retains each point's smallest singular stretch for
    the screen-miss diagnostic. Constraints arrest compression at the floor
    or predict a crossing during the next step.
    """

    point_stretch_prev: list  # previous smallest singular stretch at each point
    stats: dict  # run-long counters and forensics
    pending_work_cross_terms: list  # (dt*f_con.dv, dt*f_int.dv, dt), units (J,J,s)
    active_count: list  # impulse rows, or active force-barrier points, by mode

    pgs_fail: list  # cell: the actual failed DC/KIN solve reason
    pgs_forensic: list  # cell: the row that failed, for the summary

    # Field-update outputs shared with the timestep and oscillator checks.
    dt_factor: list = field(default_factory=lambda: [1.0])
    barrier_potential: list = field(default_factory=lambda: [0.0])  # current potential [J]
    had_force: list = field(default_factory=lambda: [False])
    barrier_stiffness_ratio: list = field(default_factory=lambda: [0.0])
    force_live: list = field(default_factory=lambda: [False])
    n_floor: list = field(default_factory=lambda: [0])
    # Local GP support of the live PK1 fields. None means discover from
    # fields; an empty int64 array certifies that every local field is
    # zero. Replaced on every field refresh, including restored kinematics
    # and absent SVD.
    force_point_ids: list = field(default_factory=lambda: [None])

    # dt_factor   holder: descriptive 1/sqrt(1+barrier_stiffness_ratio)
    # barrier_potential: current force-barrier potential, a conservativity
    # diagnostic
    # had_force   cell: local fields need clearing after a populated
    #             evaluation
    # barrier_stiffness_ratio: maximum barrier/reference modulus ratio,
    # reduced by MPI MAX in update_dc_fields. It scales a reference
    # frequency-squared bound; it is not a measured frequency.
    # force_live  cell: globally agreed force channel for work/assembly
    #             this step
    # n_floor     cell:  cfg.distortion.dc_d_floor engagement counter

    @staticmethod
    def initial_stats() -> dict[str, float]:
        return {
            "sigma3_min_run": 1.0,
            "miss": 0,
            "pgs_overflow": 0,
            "ke_gain_events": 0,
            "lam_max": 0.0,
            "first_logged": False,
            "KEinj_dc": 0.0,
            "sigma3_min_cor": 1.0,
            "n_rows_cor": 0,
        }

    @classmethod
    def build(
        cls,
        *,
        pgs_fail: list[str | None],
        pgs_forensic: list[tuple[str, str, str] | None],
    ) -> "DistortionControlState":
        return cls([None], cls.initial_stats(), [None], [0], pgs_fail, pgs_forensic)


@dataclass(frozen=True, slots=True)
class CornerForceState:
    """Live force/scratch/evidence, not the CornerForcePairs geometry."""

    force: "ArrayVector"
    array: np.ndarray
    knode: np.ndarray
    stats: dict
    cache: "CornerForcePairCache" = field(
        default_factory=CornerForcePairCache
    )  # the activity-selected pair tables

    @staticmethod
    def initial_stats() -> dict[str, float]:
        return {
            "n_pairs_step": 0,
            "n_pairs_prev": 0,
            "n_pairs_max": 0,
            "gmin_run": 0.0,
            "fmax_run": 0.0,
            "wmax_pre": 0.0,
            "footout": 0,
            "ndegen": 0,
            "geom_exact_fail": 0,
            "geom_kink": 0,
            "geom_secant_n": 0,
            "floor_events": 0,
            "dtviol": 0,
            "dtcap": 0,
            "E_stored": 0.0,
            "E_removed": 0.0,
            "dL_resid": 0.0,
            "guard_vmax": 0.0,
            "np_min": float("inf"),
            "np_nonfinite": False,
            "first_logged": False,
        }

    @classmethod
    def build(cls, vector: "ArrayVector", n_vertices: int) -> "CornerForceState":
        force = vector.CreateVector()
        force[:] = 0.0
        return cls(force, as_array(force), np.zeros(n_vertices), cls.initial_stats())


def _corner_force_gram_resolved(
    a: float | npt.NDArray[np.floating[Any]],
    b: float | npt.NDArray[np.floating[Any]],
    c: float | npt.NDArray[np.floating[Any]],
    length: float | npt.NDArray[np.floating[Any]],
) -> np.bool_ | npt.NDArray[np.bool_]:
    """Refuse a Gram determinant dominated by its dot/product roundoff.

    The cross-product normal can be resolvable even when a*c-b*b rounds to
    zero. The 32-epsilon cancellation allowance covers both three-term dots
    and the final products/subtraction; it is a numerical-domain guard, not
    an element erosion or physical compression threshold.
    """
    ac, bb = a * c, b * b
    determinant = ac - bb
    error = 32.0 * np.finfo(float).eps * (np.abs(ac) + bb)
    return np.isfinite(determinant) & (
        determinant > np.maximum(error, 1e-24 * np.maximum(length**4, 1e-300))
    )


def _corner_force_dot(
    a: npt.NDArray[np.floating[Any]], b: npt.NDArray[np.floating[Any]]
) -> npt.NDArray[np.floating[Any]]:
    """Return the canonical three-component fold shared by all geometry."""
    product = a * b
    return (product[..., 0] + product[..., 1]) + product[..., 2]


def _corner_force_geometry_exact_rows(
    cfg: "Config",
    xa: npt.NDArray[np.float64],
    xb: npt.NDArray[np.float64],
    xd: npt.NDArray[np.float64],
    xe: npt.NDArray[np.float64],
    sref: float,
    L0: float,
    Ke: float,
    *,
    active_side: bool = False,
    geometry: tuple[npt.NDArray[np.float64], float, npt.NDArray[np.float64], float, float]
    | None = None,
) -> tuple[npt.NDArray[np.float64] | None, bool | np.bool_]:
    """Return exact branchwise Jacobian row sums of one CORNER_FORCE map.

    The 12 input coordinates are differentiated analytically through the
    evolving triangle normal, signed node-to-plane gap, rational barrier,
    perpendicular-foot barycentric solve, signed weights, and
    equal/opposite force distribution. The optional active_side evaluates
    an onset tangent for direct callers. Production inactive onset rows use
    the separate closed-form block in evaluate_corner_force_reference,
    without applying a force.

    Returns (rows, kink), where rows[q] is an infinity-norm Jacobian
    row-sum bound for output node q and kink identifies the barrier-floor
    branch boundary. Degenerate geometry returns (None, True).
    """
    X = np.vstack([xa, xb, xd, xe]).astype(float)
    if not np.all(np.isfinite(X)) or not np.isfinite(L0) or L0 <= 0.0:
        return None, True
    nvar = 12
    dX = np.eye(nvar, dtype=float).reshape(4, 3, nvar)
    xa, xb, xd, xe = X
    dxa, dxb, dxd, dxe = dX

    E1 = xd - xb
    E2 = xe - xb
    dE1 = dxd - dxb
    dE2 = dxe - dxb
    nr = np.cross(E1, E2) if geometry is None else geometry[0]
    dnr = (np.cross(dE1.T, E2) + np.cross(E1, dE2.T)).T
    nrn = float(np.sqrt(_corner_force_dot(nr, nr))) if geometry is None else float(geometry[1])
    if not np.isfinite(nrn) or nrn < 1e-12 * L0 * L0:
        return None, True
    dnrn = np.einsum("i,ik->k", nr, dnr) / nrn
    n = float(sref) * nr / nrn if geometry is None else geometry[2]
    dn = float(sref) * (dnr / nrn - nr[:, None] * dnrn[None, :] / (nrn * nrn))

    ra = xa - xb
    dra = dxa - dxb
    gd = float(_corner_force_dot(n, ra)) if geometry is None else float(geometry[3])
    dgd = np.einsum("ik,i->k", dn, ra) + np.einsum("i,ik->k", n, dra)
    activation = cfg.distortion.dc_r
    rL = activation * float(L0)
    g = gd - activation * float(L0) if geometry is None else float(geometry[4])
    if g >= 0.0 and not active_side:
        return np.zeros(4), False
    ge = min(g, 0.0)
    uraw = 1.0 + ge / rL
    umin = 1.0 / 1024.0
    u = max(uraw, umin)
    kink = abs(uraw - umin) <= 64.0 * np.finfo(float).eps
    F = -float(Ke) * ge / u
    if uraw > umin:
        dF = (-float(Ke) / (u * u)) * dgd
    else:
        dF = (-float(Ke) / umin) * dgd
    fv = F * n
    dfv = n[:, None] * dF[None, :] + F * dn

    # Perpendicular foot coordinates in the moving neighbor plane.
    q = ra - gd * n
    dq = dra - n[:, None] * dgd[None, :] - gd * dn
    e11 = float(_corner_force_dot(E1, E1))
    e12 = float(_corner_force_dot(E1, E2))
    e22 = float(_corner_force_dot(E2, E2))
    de11 = 2.0 * np.einsum("i,ik->k", E1, dE1)
    de12 = np.einsum("i,ik->k", E2, dE1) + np.einsum("i,ik->k", E1, dE2)
    de22 = 2.0 * np.einsum("i,ik->k", E2, dE2)
    b1 = float(_corner_force_dot(E1, q))
    b2 = float(_corner_force_dot(E2, q))
    db1 = np.einsum("i,ik->k", q, dE1) + np.einsum("i,ik->k", E1, dq)
    db2 = np.einsum("i,ik->k", q, dE2) + np.einsum("i,ik->k", E2, dq)
    G = np.array([[e11, e12], [e12, e22]], dtype=float)
    if not _corner_force_gram_resolved(e11, e12, e22, L0):
        return None, True
    coeff = np.linalg.solve(G, np.array([b1, b2]))
    # All coordinate derivatives share the same Gram matrix. Factor it once
    # for the twelve RHS columns instead of dispatching twelve tiny solves.
    dG = np.stack((de11, de12, de12, de22), axis=1).reshape(nvar, 2, 2)
    rhs = np.column_stack((db1, db2)) - dG @ coeff
    dcoeff = np.linalg.solve(G, rhs.T)
    al, be = float(coeff[0]), float(coeff[1])
    w = np.array([1.0 - al - be, al, be], dtype=float)
    dw = np.vstack([-dcoeff[0] - dcoeff[1], dcoeff[0], dcoeff[1]])

    # Signed foot weights are retained: they are the exact gradient of the
    # moving-plane gap and preserve both potential conjugacy and moment.

    jac = np.empty((4, 3, nvar), dtype=float)
    jac[0] = dfv
    for j in range(3):
        jac[j + 1] = -w[j] * dfv - fv[:, None] * dw[j][None, :]
    if not np.all(np.isfinite(jac)):
        return None, True
    rows = np.max(np.sum(np.abs(jac), axis=2), axis=1)
    if kink:
        # At the floor the two continuous force branches have different
        # slopes. The full Jacobian is affine in that scalar slope, so the
        # maximum of the two absolute row sums bounds every limiting
        # tangent.
        slopes = np.array([-float(Ke) / umin, -float(Ke) / (u * u)])
        dfv_limits = (
            n[None, :, None] * (slopes[:, None, None] * dgd[None, None, :]) + F * dn[None, :, :]
        )
        jac_limits = np.empty((2, 4, 3, nvar), dtype=float)
        jac_limits[:, 0] = dfv_limits
        for j in range(3):
            jac_limits[:, j + 1] = -w[j] * dfv_limits - fv[None, :, None] * dw[j][None, None, :]
        if not np.all(np.isfinite(jac_limits)):
            return None, True
        rows = np.maximum(rows, np.max(np.sum(np.abs(jac_limits), axis=3), axis=(0, 2)))
    return rows, kink


def evaluate_corner_force(
    dt_step_loc: float,
    *,
    cfg: "Config",
    pairs: "CornerForcePairs",
    ref_coords: npt.NDArray[np.float64],
    n_verts: int,
    knode: npt.NDArray[np.float64],
    stats: dict[str, float],
    fdc_arr: npt.NDArray[np.float64],
    u_h: "ArrayField | NodalField",
    cells: "CellActivity",
    mask_free: npt.NDArray[np.bool_],
    monf: TextIO,
    step: int,
    time: float,
    parallel: "DistributedRegnControl | None" = None,
    kernels: "RegnControlKernels | None" = None,
    cache: "CornerForcePairCache | None" = None,
) -> None:
    """Evaluate owned pairs, assemble forces/rows, agree on evidence."""
    from contextlib import nullcontext

    from imppy.mpi.distributed import collective_phase
    from imppy.regncontrol.kernels import python_kernels

    kernels = python_kernels() if kernels is None else kernels
    prior = dict(stats)
    with (
        collective_phase(parallel.comm, "CORNER_FORCE owned pairs")
        if parallel is not None
        else nullcontext()
    ):
        kernels.corner_force_eval(
            dt_step_loc,
            cfg=cfg,
            pairs=pairs,
            ref_coords=ref_coords,
            n_verts=n_verts,
            knode=knode,
            stats=stats,
            fdc_arr=fdc_arr,
            u_h=u_h,
            cells=cells,
            mask_free=mask_free,
            monf=monf,
            step=step,
            time=time,
            cache=cache,
            log_first=parallel is None,
        )
    if parallel is not None:
        # the agreed pair count decides the force cumulation: with no pair
        # active on any rank the force vector is identically zero
        # everywhere and its shared-support cumulation is a no-op -- one
        # full-vector exchange per step saved on the steps before and after
        # the activations (all but a few of them). The stiffness rows are
        # cumulated every step: the inactive onset rows are not zero.
        knode[:] = parallel.assemble_nodes(knode)
        sum_keys = ("ndegen", "geom_exact_fail", "footout", "dL_resid", "geom_kink", "floor_events")
        # the statistics' three reductions (sums, maxima, a minimum) in ONE
        # mixed Allreduce: the minimum travels as the maximum of its
        # negative (exact)
        totals, maxima = parallel.mixed(
            [stats[key] - prior[key] for key in sum_keys]
            + [stats["n_pairs_step"], stats["E_stored"]],
            [stats["wmax_pre"], stats["fmax_run"], stats["first_logged"], -stats["gmin_run"]],
        )
        if totals[-2] > 0.0:  # agreed on every rank: the same branch everywhere
            parallel.assemble_vector(fdc_arr)
        for key, delta in zip(sum_keys, totals[: len(sum_keys)]):
            value = prior[key] + delta
            stats[key] = float(value) if key == "dL_resid" else int(value)
        for key, value in zip(("wmax_pre", "fmax_run"), maxima[:2]):
            stats[key] = float(value)
        stats["gmin_run"] = float(-maxima[3])
        stats["n_pairs_step"] = int(totals[-2])
        stats["n_pairs_max"] = max(prior["n_pairs_max"], stats["n_pairs_step"])
        stats["E_stored"] = float(totals[-1])
        stats["first_logged"] = bool(maxima[2])
        if stats["first_logged"] and not prior["first_logged"] and parallel.comm.rank == 0:
            monf.write(
                f"# CORNER_FORCE first activation t={time:.6e} step={step} "
                f"pairs={stats['n_pairs_step']}\n"
            )
            monf.flush()


def evaluate_corner_force_compiled(
    dt_step_loc: float,
    *,
    evaluate: Callable[..., Any],
    cfg: "Config",
    pairs: "CornerForcePairs",
    ref_coords: npt.NDArray[np.float64],
    n_verts: int,
    knode: npt.NDArray[np.float64],
    stats: dict[str, float],
    fdc_arr: npt.NDArray[np.float64],
    u_h: "ArrayField | NodalField",
    cells: "CellActivity | SimpleNamespace",
    mask_free: npt.NDArray[np.bool_],
    monf: TextIO,
    step: int,
    time: float,
    cache: "CornerForcePairCache | None" = None,
    log_first: bool = True,
) -> None:
    """Pack owned pairs once; keep reference scatter order and evidence.

    cache: the CornerForcePairCache of the live CornerForceState (None: a
    throwaway one, same arithmetic).
    """
    stats["n_pairs_step"] = 0
    stats["E_stored"] = 0.0
    fdc_arr[:] = 0.0
    knode[:] = 0.0
    activity = np.asarray(cells.array)[pairs.pel]
    # the activity-selected tables come from the pair cache; the current
    # coordinates are gathered ONCE from X + u with the cached raveled
    # index (X[v] + u[v] and (X + u)[v] are the same additions, bit for
    # bit).
    sel = (CornerForcePairCache() if cache is None else cache).select(pairs, activity)
    ii = sel.ii
    if not len(ii):
        return
    vertices = sel.vertices
    u = as_array(u_h.vec).reshape(3, n_verts).T
    coords = (ref_coords + u).take(sel.flat, axis=0).reshape(-1, 4, 3)
    activation = cfg.distortion.dc_r
    forces, rows, evidence, flags = evaluate(
        coords, sel.sref, sel.L0, sel.Ke * activity[ii], activation
    )
    refused = int(np.count_nonzero(flags & 64))
    if refused:
        stats["geom_exact_fail"] += refused
        raise FloatingPointError(f"CORNER_FORCE unresolved corner Gram geometry: {refused} pair(s)")
    failed = int(np.count_nonzero(flags & 4))
    if failed:
        stats["geom_exact_fail"] += failed
        raise FloatingPointError(
            f"CORNER_FORCE unavailable geometric stiffness bound: {failed} pair(s)"
        )
    active = (flags & 2) != 0
    stats["ndegen"] += int(np.count_nonzero(flags & 1))
    stats["geom_exact_fail"] += int(np.count_nonzero(flags & 4))
    stats["geom_kink"] += int(np.count_nonzero(flags & 8))
    stats["footout"] += int(np.count_nonzero(flags & 16))
    stats["floor_events"] += int(np.count_nonzero(flags & 32))
    # Reference: inactive onset rows scatter by role, then active Jacobians
    # by pair. Keep that ordering even where local vertices are shared. one
    # np.bincount over the concatenated (index, weight) streams in exactly
    # that order accumulates every node's sum in the same sequence as the
    # np.add.at calls it replaces (a sequential per-bin accumulation from
    # zero): bit-identical, 6x cheaper. knode was zeroed above.
    inactive = (~active) & ((flags & 1) == 0)
    any_active = bool(np.any(active))
    if not any_active and np.all(inactive):
        # the common case (no pair active, none degenerate): every row,
        # column-major
        knode[:] = np.bincount(sel.columns, weights=rows.T.ravel(), minlength=n_verts)[:n_verts]
        return
    index = np.concatenate((vertices[inactive].T.ravel(), vertices[active].ravel()))
    weight = np.concatenate((rows[inactive].T.ravel(), rows[active].ravel()))
    knode[:] = np.bincount(index, weights=weight, minlength=n_verts)[:n_verts]
    if not any_active:
        return
    active_vertices = vertices[active].T.ravel()  # column-major: j outer, pair inner
    active_forces = forces[active]  # (m, 4, 3)
    for c in range(3):
        fdc_arr[c * n_verts : (c + 1) * n_verts] += np.bincount(
            active_vertices, weights=active_forces[:, :, c].T.ravel(), minlength=n_verts
        )[:n_verts]
    fdc_arr[~mask_free] = 0.0
    ev = evidence[active]
    count = int(np.count_nonzero(active))
    stats["n_pairs_step"] = count
    stats["n_pairs_max"] = max(stats["n_pairs_max"], count)
    stats["wmax_pre"] = max(stats["wmax_pre"], float(ev[:, 2].max()))
    stats["gmin_run"] = min(stats["gmin_run"], float(ev[:, 0].min()))
    stats["fmax_run"] = max(stats["fmax_run"], float(ev[:, 1].max()))
    stats["dL_resid"] += abs(float(dt_step_loc)) * float(ev[:, 3].sum())
    stats["E_stored"] = float(ev[:, 4].sum())
    if not stats["first_logged"]:
        if log_first:
            monf.write(f"# CORNER_FORCE first activation t={time:.6e} step={step} pairs={count}\n")
            monf.flush()
        stats["first_logged"] = True


def _corner_force_barrier_potential(x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Evaluate -x-log(1-x) on the active branch, 0 <= x < 1.

    For x <= 2^-10 the positive series through x^7 has relative remainder
    at most x^6/(4*(1-x)) < 2.2e-19. This avoids cancellation even when the
    potential is far below one ULP of x. The remaining branch uses log1p so
    forming 1-x cannot lose the small gap; its relative sensitivity to one
    ULP of log1p is about 2u/x, about 2e-13 just above the switch. The
    series remainder alone is not a bound on total rounded error. This
    numerical switch changes neither the force law nor its
    denominator-floor continuation.
    """
    x = np.asarray(x, dtype=float)
    result = np.empty_like(x)
    small = x <= 1.0 / 1024.0
    s = x[small]
    result[small] = (s * s) * (
        0.5 + s * (1.0 / 3.0 + s * (0.25 + s * (0.2 + s * (1.0 / 6.0 + s / 7.0))))
    )
    large = x[~small]
    result[~small] = -large - np.log1p(-large)
    return result


def evaluate_corner_force_reference(
    dt_step_loc: float,
    *,
    cfg: "Config",
    pairs: "CornerForcePairs",
    ref_coords: npt.NDArray[np.float64],
    n_verts: int,
    knode: npt.NDArray[np.float64],
    stats: dict[str, float],
    fdc_arr: npt.NDArray[np.float64],
    u_h: "ArrayField | NodalField",
    cells: "CellActivity | SimpleNamespace",
    mask_free: npt.NDArray[np.bool_],
    monf: TextIO,
    step: int,
    time: float,
    cache: "CornerForcePairCache | None" = None,
    log_first: bool = True,
) -> None:
    """Evaluate the corner penalty and exact geometric stiffness rows.

    For corner a and neighboring plane nodes b,d,e, n_hat is the reference-
    oriented current plane normal and g = n_hat.(x_a-x_b) - activation*L0.
    The impulse supplement uses activation=dc_r and a zero-height pole.
    With rL=activation*L0 and u=max(1+g/rL,1/1024), an active pair has
    F=-Ke*g/u. Signed perpendicular-foot barycentric reactions preserve
    resultant and moment. Degenerate normals are skipped and counted;
    unresolved Gram or derivative bounds refuse the evaluation. This
    function publishes current stored potential; DeferredWork separately
    stages interval forces and integrates their work.
    """
    # THE CORNER_FORCE INPUT CONTRACT. `pairs` is built once and frozen
    # -- which node quadruples the barrier acts on, and their reference
    # state. The rest are live: knode and fdc_arr are accumulators this
    # call fills, stats persists across the run, and the fields arrive from
    # the time loop.
    _corner_force_pel = pairs.pel
    _corner_force_va, _corner_force_vb = pairs.va, pairs.vb
    _corner_force_vd, _corner_force_ve = pairs.vd, pairs.ve
    _corner_force_L0, _corner_force_sref = pairs.L0, pairs.sref
    # THE ACTIVITY CONTRACT : a pair exists while its element does
    # (activity > 0) and its stiffness carries the element's activity, so
    # the force F = -Ke g/u, the tangent Ke/u^2 (both Gershgorin
    # accumulations) and the stored barrier potential scale together and
    # stay conjugate; a deleted element's pairs contribute nothing.
    _a_pair = np.asarray(cells.array, dtype=float)[_corner_force_pel]
    _corner_force_Ke = pairs.Ke * _a_pair
    _corner_force_knode, _corner_force_stats, _fdc_arr = knode, stats, fdc_arr
    _ref_coords, _nv = ref_coords, n_verts

    st = _corner_force_stats
    st["n_pairs_step"] = 0
    _fdc_arr[:] = 0.0
    _corner_force_knode[:] = 0.0
    st["E_stored"] = 0.0
    if _corner_force_va.size == 0:
        return
    _pm = _a_pair > 0.0
    if not np.any(_pm):
        return
    ii = np.where(_pm)[0]
    ua = as_array(u_h.vec)

    def _pos(v_idx: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        return np.stack(
            [
                _ref_coords[v_idx, 0] + ua[v_idx],
                _ref_coords[v_idx, 1] + ua[v_idx + _nv],
                _ref_coords[v_idx, 2] + ua[v_idx + 2 * _nv],
            ],
            axis=1,
        )

    va = _corner_force_va[ii]
    vb = _corner_force_vb[ii]
    vd = _corner_force_vd[ii]
    ve = _corner_force_ve[ii]
    xa = _pos(va)
    xb = _pos(vb)
    xd = _pos(vd)
    xe = _pos(ve)
    E1 = xd - xb
    E2 = xe - xb
    nraw = np.cross(E1, E2)
    nn = np.sqrt(_corner_force_dot(nraw, nraw))
    L0 = _corner_force_L0[ii]
    okm = nn >= 1e-12 * L0 * L0
    st["ndegen"] += int(np.count_nonzero(~okm))
    if not np.any(okm):
        return
    # Validate ALL active-material pairs before any force/row publication,
    # including inactive barriers whose onset stiffness must be available.
    gram_ok = _corner_force_gram_resolved(
        _corner_force_dot(E1, E1), _corner_force_dot(E1, E2), _corner_force_dot(E2, E2), L0
    )
    refused = int(np.count_nonzero(okm & ~gram_ok))
    if refused:
        st["geom_exact_fail"] += refused
        raise FloatingPointError(f"CORNER_FORCE unresolved corner Gram geometry: {refused} pair(s)")
    ra = xa - xb
    nhat = (_corner_force_sref[ii][okm])[:, None] * nraw[okm] / nn[okm][:, None]
    gdist = _corner_force_dot(nhat, ra[okm])
    activation = cfg.distortion.dc_r
    g = gdist - activation * L0[okm]
    act = g < 0.0
    n_act = int(np.count_nonzero(act))

    # Active-set closure: an inactive unilateral pair has zero force but a
    # finite restoring tangent on the g=0 side. Include that exact onset
    # bound before activation so the controller never relies on a
    # one-step-lagged pair list. For signed point-to-plane distance,
    # grad(g) = [n, -w_b*n, -w_d*n, -w_e*n], with the UNCLAMPED
    # perpendicular-foot barycentric coordinates. At F=0 all normal/weight
    # derivative terms are multiplied by zero, leaving this closed-form
    # Jacobian row sum.
    _ok_idx = ii[okm]
    _ina = ~act
    if np.any(_ina):
        _E1i = E1[okm][_ina]
        _E2i = E2[okm][_ina]
        _rai = ra[okm][_ina]
        _ni = nhat[_ina]
        _gdi = gdist[_ina]
        _qi = _rai - _gdi[:, None] * _ni
        _e11i = _corner_force_dot(_E1i, _E1i)
        _e12i = _corner_force_dot(_E1i, _E2i)
        _e22i = _corner_force_dot(_E2i, _E2i)
        _deti = _e11i * _e22i - _e12i * _e12i
        # Every lane here has passed the whole-batch Gram admission above.
        _b1i = _corner_force_dot(_E1i, _qi)
        _b2i = _corner_force_dot(_E2i, _qi)
        _ali = (_e22i * _b1i - _e12i * _b2i) / _deti
        _bei = (_e11i * _b2i - _e12i * _b1i) / _deti
        _wraw = np.stack([1.0 - _ali - _bei, _ali, _bei], axis=1)
        _Wg = np.sum(np.abs(_wraw), axis=1)
        _base = (
            _corner_force_Ke[_ok_idx[_ina]]
            * np.max(np.abs(_ni), axis=1)
            * np.sum(np.abs(_ni), axis=1)
            * (1.0 + _Wg)
        )
        _pi = _ok_idx[_ina]
        np.add.at(_corner_force_knode, _corner_force_va[_pi], _base)
        np.add.at(_corner_force_knode, _corner_force_vb[_pi], np.abs(_wraw[:, 0]) * _base)
        np.add.at(_corner_force_knode, _corner_force_vd[_pi], np.abs(_wraw[:, 1]) * _base)
        np.add.at(_corner_force_knode, _corner_force_ve[_pi], np.abs(_wraw[:, 2]) * _base)
    if n_act == 0:
        return
    # subset to the active pairs
    jj = ii[okm][act]
    va = _corner_force_va[jj]
    vb = _corner_force_vb[jj]
    vd = _corner_force_vd[jj]
    ve = _corner_force_ve[jj]
    xa = xa[okm][act]
    xb = xb[okm][act]
    xd = xd[okm][act]
    xe = xe[okm][act]
    E1 = E1[okm][act]
    E2 = E2[okm][act]
    ra = ra[okm][act]
    nhat = nhat[act]
    gdist = gdist[act]
    g = g[act]
    raw_normals, normal_lengths = nraw[okm][act], nn[okm][act]
    Ke = _corner_force_Ke[jj]
    # The potential span is the activation height above the zero-height
    # pole.
    _rL0 = activation * L0[okm][act]
    _u = np.maximum(1.0 + g / _rL0, 1.0 / 1024.0)
    st["floor_events"] += int(np.count_nonzero(1.0 + g / _rL0 < 1.0 / 1024.0))
    F = -Ke * g / _u  # > 0 (unilateral), barrier
    fvec = F[:, None] * nhat  # force on node a
    # Barycentric foot weights; the cancelling Gram determinant was checked
    # before either branch. A denominator floor cannot repair unresolved
    # data.
    q = ra - gdist[:, None] * nhat
    e11 = _corner_force_dot(E1, E1)
    e12 = _corner_force_dot(E1, E2)
    e22 = _corner_force_dot(E2, E2)
    b1 = _corner_force_dot(E1, q)
    b2 = _corner_force_dot(E2, q)
    detg = e11 * e22 - e12 * e12
    al = (e22 * b1 - e12 * b2) / detg
    be = (e11 * b2 - e12 * b1) / detg
    wb = 1.0 - al - be
    wd = al
    we = be
    _Wpre = np.abs(wb) + np.abs(wd) + np.abs(we)
    st["wmax_pre"] = max(st["wmax_pre"], float(_Wpre.max()))
    _negm = (wb < 0.0) | (wd < 0.0) | (we < 0.0)
    st["footout"] += int(np.count_nonzero(_negm))
    # Do not clamp: signed barycentric reactions are -dU/dx for the barrier
    # potential, preserve exact linear/angular momentum, and remain stable
    # because their absolute row sums enter the operator budget below.
    # scatter: node a gets +f, neighbors get -w_i*f (Delta-P = 0 exact)
    for _c in range(3):
        np.add.at(_fdc_arr, va + _c * _nv, fvec[:, _c])
        np.add.at(_fdc_arr, vb + _c * _nv, -wb * fvec[:, _c])
        np.add.at(_fdc_arr, vd + _c * _nv, -wd * fvec[:, _c])
        np.add.at(_fdc_arr, ve + _c * _nv, -we * fvec[:, _c])
    # Intrinsic angular-impulse residual before support reactions are
    # removed. Signed foot weights make this zero to floating-point
    # roundoff.
    _tau_pair = (
        np.cross(xa, fvec)
        + np.cross(xb, -wb[:, None] * fvec)
        + np.cross(xd, -wd[:, None] * fvec)
        + np.cross(xe, -we[:, None] * fvec)
    )
    st["dL_resid"] += abs(float(dt_step_loc)) * float(np.sum(np.linalg.norm(_tau_pair, axis=1)))
    _fdc_arr[~mask_free] = 0.0  # Dirichlet-clean (Pfree re-projects the rhs too)
    # Exact branchwise local-force Jacobian row sums. Every evolving smooth
    # geometry term is differentiated analytically. At the barrier-floor
    # kink, both limiting branch rows enter the comparison. An unavailable
    # derivative refuses this evaluation: a material-only fallback omits
    # geometric terms and cannot authorize a timestep.
    for _qg in range(n_act):
        _kr, _kink = _corner_force_geometry_exact_rows(
            cfg,
            xa[_qg],
            xb[_qg],
            xd[_qg],
            xe[_qg],
            _corner_force_sref[jj[_qg]],
            _corner_force_L0[jj[_qg]],
            Ke[_qg],
            geometry=(raw_normals[_qg], normal_lengths[_qg], nhat[_qg], gdist[_qg], g[_qg]),
        )
        if _kr is None or not np.all(np.isfinite(_kr)):
            st["geom_exact_fail"] += 1
            raise FloatingPointError("CORNER_FORCE unavailable geometric stiffness bound")
        if _kink:
            st["geom_kink"] += 1
        _corner_force_knode[va[_qg]] += float(_kr[0])
        _corner_force_knode[vb[_qg]] += float(_kr[1])
        _corner_force_knode[vd[_qg]] += float(_kr[2])
        _corner_force_knode[ve[_qg]] += float(_kr[3])
    # Statistics and the rational barrier's stored potential (including its
    # floor).
    st["n_pairs_step"] = n_act
    st["n_pairs_max"] = max(st["n_pairs_max"], n_act)
    st["gmin_run"] = min(st["gmin_run"], float(g.min()))
    st["fmax_run"] = max(st["fmax_run"], float(F.max()))
    # Integrated corner force, with a quadratic continuation at the
    # denominator floor.
    _raw_x = -g / _rL0
    _x = np.minimum(_raw_x, 1.0 - 1.0 / 1024.0)
    # Below the denominator floor F=-Ke*g/u_floor is linear, not constant.
    # Integrate that branch with a continuous value and derivative at the
    # join.
    _potential = _corner_force_barrier_potential(_x)
    _potential += ((_raw_x - _x) * (_raw_x + _x)) / (2.0 / 1024.0)
    st["E_stored"] = float(np.sum(Ke * _rL0 * _rL0 * _potential))
    if not st["first_logged"]:
        if log_first:
            monf.write(f"# CORNER_FORCE first activation t={time:.6e} step={step} pairs={n_act}\n")
            monf.flush()
        st["first_logged"] = True


# -------------------------------------------------------------------------
# THE VELOCITY-LEVEL CHANNEL (dc_mode='impulse'):
# DistortionReferenceTables, DistortionControlState and apply_dc_impulse
# are the other unit. It answers by projecting the velocity.


# GP force control and velocity-level impulse control are separate modes.
# The corner-to-plane CORNER_FORCE pairs below supplement impulse control;
# they are not used by the GP force mode.
# -------------------------------------------------------------------------
def arm_corner_force_pairs(
    *,
    cfg: "Config",
    pel: npt.NDArray[np.int64],
    va: npt.NDArray[np.int64],
    vb: npt.NDArray[np.int64],
    vd: npt.NDArray[np.int64],
    ve: npt.NDArray[np.int64],
    L0: npt.NDArray[np.float64],
    Xa: npt.NDArray[np.float64],
    Xb: npt.NDArray[np.float64],
    Xd: npt.NDArray[np.float64],
    Xe: npt.NDArray[np.float64],
    elmat: npt.NDArray[np.int32],
    n_elsel: int,
) -> tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Decide which corner pairs are ARMED, from reference geometry alone.

    s_ref orients the corner relative to its three neighbours' plane; d_ref
    is its reference altitude and g_ref = d_ref - r*L0 its reference gap.
    Require g_ref > 0 so the barrier does not push on undeformed geometry.

    For the impulse-mode CORNER_FORCE supplement, pairs with g_ref <= 0 are
    excluded at construction, counted and reported. Velocity-level
    constraints retain their independent role. GP force mode is a separate
    formulation and does not use these pairs.

    Xa/Xb/Xd/Xe are the reference vertex coordinates of the four corner
    nodes, gathered by the caller because they come from the mesh and this
    module consumes only coordinates. Everything after that gather is
    arithmetic, which is why it lives here and the gather does not.

    Returns the seven arrays build_corner_force_pairs consumes, filtered.
    """
    selected = dc_body_mask(cfg, elmat)
    if selected is not None:
        keep = selected[pel]
        pel, va, vb, vd, ve, L0, Xa, Xb, Xd, Xe = (  # type: ignore[assignment]
            value[keep] for value in (pel, va, vb, vd, ve, L0, Xa, Xb, Xd, Xe)
        )
        n_elsel = int(np.count_nonzero(selected))
    _nrr = np.cross(Xd - Xb, Xe - Xb)
    _nrn = np.linalg.norm(_nrr, axis=1)
    # production invariant — explicit raise, survives python -O
    if not (va.size == 0 or float(_nrn.min()) > 0.0):
        raise RuntimeError("degenerate reference neighbor triangle")
    _dsg = np.einsum("pi,pi->p", _nrr, Xa - Xb) / np.maximum(_nrn, 1e-300)
    sref = np.sign(_dsg)
    dref = np.abs(_dsg)
    # production invariant — explicit raise, survives python -O
    if not (va.size == 0 or float(dref.min()) > 0.0):
        raise RuntimeError("flat reference corner")
    activation = cfg.distortion.dc_r
    gref = dref - activation * L0
    # Init gate: EVERY pristine corner strictly outside the offset plane
    # (exact t=0 inactivity of the armed pair set; bit-identity of the
    # zero-activation path). Sliver-wedge corners (graded plate and
    # projectile prisms) can have reference altitude d_ref < r*L0. The
    # g_ref > 0 admission condition then cannot hold; arming such a pair
    # would push on PRISTINE geometry (fighting the reference shape —
    # exactly what the gate exists to forbid). Resolution that preserves
    # the invariant with NO change to the force law and NO new constant:
    # reference-degenerate pairs are EXCLUDED at init, counted and printed
    # (velocity-level GP/corner rows remain their backstop); the gate then
    # holds strictly on the armed set.
    if va.size:
        _excl = gref <= 0.0
        n_excl = int(np.count_nonzero(_excl))
        if n_excl:
            _em = elmat[pel[_excl]]
            print(
                f"[CORNER_FORCE] EXCLUDED {n_excl} reference-degenerate pairs "
                f"(g_ref <= 0 pristine): plate {int(np.count_nonzero(_em == 0))}, "
                f"bullet {int(np.count_nonzero(_em == 1))}; "
                f"q_c range of excluded [{float((dref[_excl] / L0[_excl]).min()):.4f}, "
                f"{float((dref[_excl] / L0[_excl]).max()):.4f}] — velocity-layer backstop retained"
            )
            _keep = ~_excl
            pel = pel[_keep]
            va = va[_keep]
            vb = vb[_keep]
            vd = vd[_keep]
            ve = ve[_keep]
            L0 = L0[_keep]
            sref = sref[_keep]
            dref = dref[_keep]
            gref = gref[_keep]
    else:
        n_excl = 0
    # production invariant — explicit raise, survives python -O
    if not (va.size == 0 or float(gref.min()) > 0.0):
        raise RuntimeError(
            "CORNER_FORCE reference-gap gate failed on armed set: min g_ref = "
            f"{float(gref.min()):.3e}"
        )
    qc = dref / np.maximum(L0, 1e-300)
    print(
        f"[CORNER_FORCE] pair cache: {va.size} pairs armed / {n_elsel} elements "
        f"({n_excl} excluded), "
        f"q_c min {float(qc.min()) if qc.size else float('nan'):.4f}, "
        f"g_ref min {float(gref.min()) if gref.size else float('nan'):.3e} m "
        f"(> 0 gate PASSED on armed set)"
    )
    return pel, va, vb, vd, ve, L0, sref


def build_corner_force_pairs(
    *,
    cfg: "Config",
    pel: npt.NDArray[np.int64],
    va: npt.NDArray[np.int64],
    vb: npt.NDArray[np.int64],
    vd: npt.NDArray[np.int64],
    ve: npt.NDArray[np.int64],
    L0: npt.NDArray[np.float64],
    sref: npt.NDArray[np.float64],
    elmat: npt.NDArray[np.int32],
    hel: npt.NDArray[np.float64],
    elverts: npt.NDArray[np.int64],
    ncor: npt.NDArray[np.int64],
    n_el: int,
    c_plate: float,
    c_bullet: float,
    mlump_arr: npt.NDArray[np.float64],
) -> "CornerForcePairs":
    """Size the force-level penalty and gather the pair tables.

    The impulse supplement uses
    K_e=corner_force_beta*m_min*(2*c_el/h_el)^2, where m_min is the
    smallest element nodal mass, c_el its P-wave speed and h_el the minimum
    distinct-reference-vertex distance. This coefficient is a numerical
    regularizer [N/m], not a calibrated material law.

    The caller supplies arrays in its local element and point layout.
    """
    selected = dc_body_mask(cfg, elmat)
    if selected is not None:
        keep = selected[pel]
        pel, va, vb, vd, ve, L0, sref = (value[keep] for value in (pel, va, vb, vd, ve, L0, sref))  # type: ignore[assignment]
    elc = np.where(elmat == 0, c_plate, c_bullet)
    mmin = np.array([float(mlump_arr[elverts[e, : int(ncor[e])]].min()) for e in range(n_el)])
    Kel = cfg.distortion.corner_force_beta * mmin * (2.0 * elc / np.maximum(hel, 1e-300)) ** 2
    Ke = Kel[pel]
    if pel.size:
        print(
            "[CORNER_FORCE] corner-force stiffness K_e "
            f"(beta={cfg.distortion.corner_force_beta:.4f}): "
            f"[{float(Ke.min()):.3e}, {float(Ke.max()):.3e}] N/m"
        )
    return CornerForcePairs(pel=pel, va=va, vb=vb, vd=vd, ve=ve, L0=L0, sref=sref, Ke=Ke)


def dc_impulse_rows_reference(
    vel_arr: npt.NDArray[np.float64],
    dt_step: float,
    *,
    cfg: "Config",
    tables: "DistortionReferenceTables",
    state: "DistortionControlState",
    n_verts: int,
    svd: "GpSvd",
    Minv_arr: npt.NDArray[np.float64],
    cells: "CellActivity",
    gp_counts: npt.NDArray[np.int64],
    mat_idx_gp: npt.NDArray[np.int32],
    u_h: "ArrayField | NodalField",
    check_all: bool = False,
) -> tuple[list[Any], list[Any], bool]:
    """Build local GP/corner rows enforcing d(sigma_m)/dt >= cdot [1/s].

    Velocity is read-only here. Rows carry their element owner for coloured
    MPI sweeps; no Gauss-point arrays leave this rank. Corner screening is
    independent of GP activation, since a folding corner may evade GP rows.
    """
    if svd.S[0] is None:
        return [], [], False
    S3 = svd.S[0][:, 2]
    # THE ACTIVITY CONTRACT : the constraint rows are the collapsing
    # points of EXISTING elements (activity > 0); the mass metric they act
    # through already carries the activity. A deleted element's points are
    # neither constrained nor counted as missed activations.
    _exist = np.repeat(np.asarray(cells.array, dtype=float) > 0.0, gp_counts)
    element_mask, point_mask = dc_masks(cfg, tables, mat_idx_gp)
    if point_mask is not None:
        _exist &= point_mask
    _S3_prev = state.point_stretch_prev[0]
    if _S3_prev is not None:
        state.stats["miss"] += int(
            np.sum((S3 < cfg.distortion.dc_r) & (_S3_prev >= cfg.distortion.dc_r_act) & _exist)
        )
    state.point_stretch_prev[0] = S3.copy()
    active = float("inf") if check_all else cfg.distortion.dc_r_act
    cand = np.isfinite(S3) & (S3 < active)
    cand &= _exist
    idx = np.where(cand)[0]
    inv_dt = 1.0 / dt_step
    _any_restore = False
    rows = []
    row_elements = []
    for g in idx:
        ei = tables.gp2el[g]
        nn = tables.nvert[ei]
        vs = tables.elverts[ei, :nn]
        for m in (2, 1, 0):  # ascending sigma (S descending)
            sig = float(svd.S[0][g, m])
            if sig >= active:
                break
            u3 = svd.U[0][g, :, m]
            v3 = svd.Vt[0][g, m, :]
            w = tables.gradN[g, :nn, :] @ v3
            ga = w[:, None] * u3[None, :]
            gv = float(
                (
                    ga[:, 0] * vel_arr[vs]
                    + ga[:, 1] * vel_arr[vs + n_verts]
                    + ga[:, 2] * vel_arr[vs + 2 * n_verts]
                ).sum()
            )
            if sig <= cfg.distortion.dc_r:
                # Arrest further compression at an already active floor.
                cdot = 0.0
                state.stats["sigma3_min_run"] = min(state.stats["sigma3_min_run"], sig)
            elif sig + dt_step * gv < cfg.distortion.dc_r:
                cdot = (cfg.distortion.dc_r - sig) * inv_dt  # predictive clamp: land AT the floor
            else:
                continue
            D = float(
                (
                    ga[:, 0] ** 2 * Minv_arr[vs]
                    + ga[:, 1] ** 2 * Minv_arr[vs + n_verts]
                    + ga[:, 2] ** 2 * Minv_arr[vs + 2 * n_verts]
                ).sum()
            )
            if D == 0.0:  # fully Dirichlet-pinned support: exact zero
                continue
            rows.append((vs, ga, D, cdot))
            row_elements.append(ei)
    # (IMPY_DC_CORNER) Corner rows: element folding is a corner-localized
    # trilinear mode in the NULL SPACE of the 8 GP sigma3 constraints (GPs
    # at +-1/sqrt3; extrapolation to corners can admit an inverted corner
    # even when every Gauss-point constraint is satisfied). Signed smallest
    # stretch s3* = sign(det F_c)*sigma3 >= cfg.distortion.dc_r at velocity
    # level; same PGS/metric/booking. Determinant-guarded prescreen:
    # skip corner iff det>0 AND 2*det/||F||_F^2 >= cfg.distortion.dc_r_act
    # (the bound 2|det|/||F||^2 <= sigma3 holds for UNSIGNED sigma3 only —
    # inverted corners are never skipped).
    if cfg.distortion.dc_corner and tables.corner_gradN is not None:
        _uarr = as_array(u_h.vec)
        _live = np.asarray(cells.array, dtype=float) > 0.0
        if element_mask is not None:
            _live &= element_mask
        _cel = np.flatnonzero(_live)
        if _cel.size:
            _ev = tables.elverts[_cel]  # (E, MAXN)
            _Ue = np.stack(
                [_uarr[_ev], _uarr[_ev + n_verts], _uarr[_ev + 2 * n_verts]], axis=2
            )  # (E,MAXN,3)
            # F[e,c,i,j] = I + sum_a Ue[e,a,i]*corner_gradN[e,c,a,j]
            _Fc = np.einsum("eai,ecaj->ecij", _Ue, tables.corner_gradN[_cel]) + np.eye(3)
            _det = np.linalg.det(_Fc)  # (E, MAXN)
            _fro2 = np.einsum("ecij,ecij->ec", _Fc, _Fc)
            _need = ~((_det > 0.0) & (2.0 * np.abs(_det) / np.maximum(_fro2, 1e-30) >= active))
            # mask out padded corner slots (gradN zero -> F = I -> det 1,
            # screened out anyway)
            _cslot = np.arange(tables.maxn)[None, :] < tables.corner_counts[_cel][:, None]  # type: ignore[index]
            _need &= _cslot
            _ne_i, _ne_c = np.where(_need)
            if _ne_i.size:
                _Uc, _Sc, _Vtc = np.linalg.svd(_Fc[_ne_i, _ne_c])
                for _k in range(_ne_i.size):
                    _eg = int(_cel[_ne_i[_k]])
                    _sgn = 1.0 if _det[_ne_i[_k], _ne_c[_k]] > 0.0 else -1.0
                    nn = int(tables.corner_counts[_eg])  # type: ignore[index]
                    vs = tables.elverts[_eg, :nn]
                    for m in (2, 1, 0):
                        sig = float(_Sc[_k, m]) * (_sgn if m == 2 else 1.0)
                        if sig >= active:
                            break
                        u3 = _Uc[_k, :, m] * (_sgn if m == 2 else 1.0)
                        v3 = _Vtc[_k, m, :]
                        w = tables.corner_gradN[_eg, _ne_c[_k], :nn, :] @ v3
                        ga = w[:, None] * u3[None, :]
                        gv = float(
                            (
                                ga[:, 0] * vel_arr[vs]
                                + ga[:, 1] * vel_arr[vs + n_verts]
                                + ga[:, 2] * vel_arr[vs + 2 * n_verts]
                            ).sum()
                        )
                        if sig <= cfg.distortion.dc_r:
                            # Arrest further compression at the floor.
                            cdot = 0.0
                            state.stats["sigma3_min_cor"] = min(state.stats["sigma3_min_cor"], sig)
                        elif sig + dt_step * gv < cfg.distortion.dc_r:
                            cdot = (cfg.distortion.dc_r - sig) * inv_dt
                        else:
                            continue
                        D = float(
                            (
                                ga[:, 0] ** 2 * Minv_arr[vs]
                                + ga[:, 1] ** 2 * Minv_arr[vs + n_verts]
                                + ga[:, 2] ** 2 * Minv_arr[vs + 2 * n_verts]
                            ).sum()
                        )
                        if D == 0.0:
                            continue
                        rows.append((vs, ga, D, cdot))
                        row_elements.append(_eg)
                        state.stats["n_rows_cor"] += 1
    return rows, row_elements, _any_restore


def _same_bits(a: npt.ArrayLike, b: npt.ArrayLike) -> bool:
    """Check bit-pattern equality of two float64 arrays of one shape."""
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return (
        a.shape == b.shape
        and a.dtype == np.float64
        and b.dtype == np.float64
        and bool(np.array_equal(a.view(np.uint64), b.view(np.uint64)))
    )


def _corner_starts(ei: npt.NDArray[np.integer[Any]], n_elements: int) -> npt.NDArray[np.int64]:
    start = np.zeros(n_elements + 1, dtype=np.int64)
    np.cumsum(np.bincount(ei, minlength=n_elements), out=start[1:])
    return start


def _screened_positions(
    screened: Sequence[
        tuple[
            npt.NDArray[np.int64],
            npt.NDArray[np.int64],
            npt.NDArray[np.int64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
        ]
    ]
    | None,
    elements: npt.NDArray[np.integer[Any]],
    ei: npt.NDArray[np.integer[Any]],
    ci: npt.NDArray[np.integer[Any]],
    fc: npt.NDArray[np.float64],
    det: npt.NDArray[np.float64],
) -> npt.NDArray[np.int64] | None:
    """Locate held screened corners in a (slot, corner) list, or None.

    Accepted only for the same element slots and bit-identical F/det at the
    same (slot, corner).
    """
    if not screened:
        return None
    previous, pei, pci, pfc, pdet = screened[0][:5]
    if (
        len(pei) == 0
        or len(previous) != len(elements)
        or not np.array_equal(previous, elements)
        or len(ei) < len(pei)
    ):
        return None
    # Complete-scan order is (slot, corner) ascending over every stored
    # corner.
    position = _corner_starts(ei, len(elements))[pei] + pci
    if (
        np.any(position >= len(ei))
        or not np.array_equal(ei[position], pei)
        or not np.array_equal(ci[position], pci)
        or not _same_bits(fc[position], pfc)
        or not _same_bits(det[position], pdet)
    ):
        return None
    return position


# (dc_scan_prefilter) Relative slack of the row-free test; see
# _ScanPrefilter.
_PREFILTER_SLACK = 2.0**-30
# Smallest component whose square remains normal in binary64. A row-free
# proof may not discard a subnormal norm contribution amplified by dt.
_NORM_COMPONENT_MIN = 2.0**-511


def _normal_square_components(
    values: npt.NDArray[np.float64], axis: int | tuple[int, ...]
) -> npt.NDArray[np.bool_]:
    absolute = np.abs(values)
    return np.all((absolute == 0.0) | (absolute >= _NORM_COMPONENT_MIN), axis=axis)  # type: ignore[no-any-return]


class _ScanPrefilter:
    """Start geometry of the optional complete-scan row-free filter.

    One instance per apply_dc_impulse (held in the private fixed-start list
    of the rebuild factory, so it only ever serves the DISCARDED scratch
    state of `rebuild`). It keeps the complete corner list (ei, ci, F,
    det), the corners certified by the start screen, the static error term
    and the signed LAPACK factors computed so far (`have` marks committed
    ones). Velocity changes between scans; the displacement does not.

    ROW-FREE TEST (Weyl, Golub & Van Loan Cor. 8.6.2).
    u = 2^-53, tau = 2^-40 >= gamma_n for n <= 4096 and >= c*u
    for c <= 2^12.
    Corner k is skipped (no LAPACK, no row) only if ALL of:
      (a) the start screen at active = dc_r_act did not return it: the
          interval program proved, for the EXACT map
          F* = I + sum_a u_a g_a^T of the represented inputs,
          2 det F*/||F*||_F^2 > dc_r_act, hence sigma_3(F*) > dc_r_act
          (||F||_F^2 >= 2 s1 s2, det = s1 s2 s3);
      (b) every entry of the computed F is finite and the computed det > 0
          (so the original sign is +1 and all three signed modes
          are >= s3^);
      (c) dt ||Fdot^||_F (1+S) + S (sqrt3 + A_u + dt A_v)
          < dc_r_act - dc_r, S = 2^-30, Fdot^ = fl(sum_{j<nn} vel_j g_j^T),
          A_u = sum_{a<W} ||u_a|| ||g_a|| (every slot of the F
          contraction), A_v = sum_{j<nn} ||vel_j|| ||g_j|| (the vertices of
          the row kernel).
    Proof that the flag-off scan makes no row for k. Computed F:
    |F^ - F*|_ij <= gamma_{W+1}(1 + sum_a |u_ai||g_aj|), so
    ||F^ - F*||_2 <= tau (sqrt3 + A_u) and
    ||F^||_2 <= (1+tau)(sqrt3 + A_u). LAPACK (dgesdd):
    s^ = sigma(F^ + E), ||E||_2 <= c u ||F^||_2, c <= 2^12; computed U, V
    columns have norm <= 1 + tau. Weyl twice:
    s^_3 >= dc_r_act - 3 tau (sqrt3 + A_u). The row kernel's rate gv^
    (distortion.hpp point_rows, <= nn + 6 roundings per term, any order or
    FMA) obeys |gv^ - u^T Fdot v^| <= tau ||u|| ||v|| A_v, and
    |u^T Fdot v^| <= ||Fdot||_2 ||u|| ||v|| <= ||Fdot||_F ||u|| ||v||, with
    ||Fdot||_F <= ||Fdot^||_F (1+tau) + tau A_v (own rounding, any order).
    So for every mode m: s^_m + fl(dt gv^_m) >= s^_3 - |dt gv^|(1+u)
    >= dc_r_act - dt ||Fdot^||_F (1+5 tau) - 4 tau (sqrt3 + A_u + dt A_v)
    > dc_r: neither `sig <= floor` nor `sig + dt*gv < floor` holds
    (rounding to nearest is monotone and dc_r is a double), so the corner
    makes no row and does not touch sigma3_min_cor, n_rows_cor or the
    restoration flag. The evaluated test (c) itself: S = 2^8 * 4 tau leaves
    >= 2^-31 sqrt3 ~ 8e-10 absolute and 2^-31 relative surplus, which
    covers its own few roundings (relative 5u) and that of dc_r_act - dc_r
    (absolute <= 2^-54 for the admitted 0 <= dc_r < dc_r_act <= 1). The
    representation guard below excludes squared norms that lose this
    relative-error premise.
    Margin size: S (sqrt3 + A_u + dt A_v) ~ 1e-9 (A_u + 2) against the 0.1
    band. The identity is therefore under the LAPACK backward-error bound
    (c <= 2^12 for 3x3), not by construction. Uncertain values (NaN/inf
    anywhere) fail (c) and take the original path; so does any failed
    internal consistency check (complete list not every stored corner,
    screen positions not found). Factors of a subset batch equal those of
    the full batch: NumPy calls one dgesdd per matrix (the dc_fast_rows
    premise).
    All nonzero components used in the squared norms of displacement,
    reference gradient, velocity and computed Fdot must have magnitude at
    least 2^-511. Otherwise their squares are subnormal, the relative-error
    premise need not hold, and dt can amplify a lost Fdot contribution.
    Such corners retain the original SVD path; this is a representation
    guard, not a deformation or velocity threshold. Nonfinite/overflowed
    margins also retain the original path.
    The skipped corners' scratch history stays NaN (they have no LAPACK
    sigma); `rebuild` discards that state. Rows, owners, order, restoration
    and stats are those of the flag-off scan.
    """

    __slots__ = ("certified", "ci", "det", "ei", "fc", "have", "sc", "static", "uc", "vc")

    certified: npt.NDArray[np.bool_]
    ci: npt.NDArray[np.int64]
    det: npt.NDArray[np.float64]
    ei: npt.NDArray[np.int64]
    fc: npt.NDArray[np.float64]
    have: npt.NDArray[np.bool_]
    sc: npt.NDArray[np.float64]
    static: npt.NDArray[np.float64]
    uc: npt.NDArray[np.float64]
    vc: npt.NDArray[np.float64]

    @classmethod
    def build(
        cls,
        u: npt.NDArray[np.float64],
        tables: "DistortionReferenceTables",
        elements: npt.NDArray[np.integer[Any]],
        cfg: "Config",
        corner_candidates: Callable[
            ...,
            tuple[
                npt.NDArray[np.int64],
                npt.NDArray[np.int64],
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
            ],
        ],
        screened: Sequence[
            tuple[
                npt.NDArray[np.int64],
                npt.NDArray[np.int64],
                npt.NDArray[np.int64],
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
            ]
        ]
        | None,
    ) -> "_ScanPrefilter":
        self = cls()
        n_el = len(elements)
        self.ei, self.ci, self.fc, self.det = corner_candidates(
            u, tables.corner_gradN, tables.elverts, tables.corner_counts, elements, float("inf")
        )
        n = len(self.ei)
        self.certified = np.zeros(n, dtype=bool)
        self.static = np.full(n, np.inf)
        self.uc = np.empty((n, 3, 3))
        self.sc = np.empty((n, 3))
        self.vc = np.empty((n, 3, 3))
        self.have = np.zeros(n, dtype=bool)
        if not n:
            return self
        start = _corner_starts(self.ei, n_el)
        # The complete list must be every stored corner in (slot, corner)
        # order.
        if not (
            np.array_equal(np.diff(start), tables.corner_counts[elements])  # type: ignore[index]
            and np.array_equal(self.ci, np.arange(n) - start[self.ei])
        ):
            return self
        si, sci, _, _ = corner_candidates(
            u,
            tables.corner_gradN,
            tables.elverts,
            tables.corner_counts,
            elements,
            cfg.distortion.dc_r_act,
        )
        position = start[si] + sci
        if len(si) and (
            np.any(position >= n)
            or not np.array_equal(self.ei[position], si)
            or not np.array_equal(self.ci[position], sci)
        ):
            return self
        certified = np.ones(n, dtype=bool)
        certified[position] = False
        nv = len(u) // 3
        with np.errstate(all="ignore"):
            certified &= np.all(np.isfinite(self.fc), axis=(1, 2)) & (self.det > 0.0)
            ev = tables.elverts[elements]
            components = tuple(u[ev + c * nv] for c in range(3))
            un = np.sqrt(sum(component**2 for component in components))  # (E, W)
            gradients = tables.corner_gradN[elements]  # type: ignore[index]
            gn = np.sqrt(np.sum(gradients**2, axis=-1))  # (E, C, W)
            self.static = math.sqrt(3.0) + np.einsum("ew,ecw->ec", un, gn)[self.ei, self.ci]
            safe_u = np.logical_and.reduce(
                [_normal_square_components(value, axis=1) for value in components]
            )
            safe_g = _normal_square_components(gradients, axis=(-1, -2))
            certified &= safe_u[self.ei] & safe_g[self.ei, self.ci]
        self.certified = certified
        position = _screened_positions(screened, elements, self.ei, self.ci, self.fc, self.det)  # type: ignore[assignment]
        if position is not None:
            # (with dc_fast_rows) the screened call's signed factors,
            # bit-checked.
            self.uc[position], self.sc[position], self.vc[position] = screened[0][5:]  # type: ignore[index]
            self.have[position] = True
        return self

    def needed(
        self,
        vel: npt.NDArray[np.float64],
        dt: float,
        tables: "DistortionReferenceTables",
        elements: npt.NDArray[np.integer[Any]],
        cfg: "Config",
    ) -> npt.NDArray[np.bool_]:
        """Return a mask of corners that may give a flag-off scan row."""
        need = np.ones(len(self.ei), dtype=bool)
        cert = np.flatnonzero(self.certified)
        if not len(cert) or not (math.isfinite(dt) and dt > 0.0):
            return need
        owners = elements[self.ei[cert]]
        nv = len(vel) // 3
        support = tables.elverts[owners]  # (P, W)
        inside = np.arange(support.shape[1])[None, :] < tables.corner_counts[owners][:, None]  # type: ignore[index]
        with np.errstate(all="ignore"):
            v = np.where(
                inside[..., None], np.stack([vel[support + c * nv] for c in range(3)], axis=2), 0.0
            )
            g = np.where(inside[..., None], tables.corner_gradN[owners, self.ci[cert]], 0.0)  # type: ignore[index]
            rate_tensor = np.einsum("pai,paj->pij", v, g)
            safe = _normal_square_components(v, axis=(1, 2)) & _normal_square_components(
                rate_tensor, axis=(1, 2)
            )
            rate = np.sqrt(np.einsum("pij,pij->p", rate_tensor, rate_tensor))
            spread = np.einsum(
                "pa,pa->p", np.sqrt(np.sum(v * v, axis=-1)), np.sqrt(np.sum(g * g, axis=-1))
            )
            lhs = dt * rate * (1.0 + _PREFILTER_SLACK) + _PREFILTER_SLACK * (
                self.static[cert] + dt * spread
            )
            free = safe & (lhs < (cfg.distortion.dc_r_act - cfg.distortion.dc_r))
        need[cert[free]] = False
        return need

    def factors(
        self, need: npt.NDArray[np.bool_]
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.bool_],
    ]:
        """Return needed-corner signed factors; `commit` adds new ones."""
        missing = need & ~self.have
        if missing.any():
            ur, sr, vr = np.linalg.svd(self.fc[missing])
            sign = np.where(self.det[missing] > 0.0, 1.0, -1.0)
            sr[:, 2] *= sign
            ur[:, :, 2] *= sign[:, None]
            self.uc[missing], self.sc[missing], self.vc[missing] = ur, sr, vr
        return self.uc[need], self.sc[need], self.vc[need], missing

    def commit(self, missing: npt.NDArray[np.bool_]) -> None:
        self.have |= missing


def _reuse_screened_corner_svd(
    screened: Sequence[
        tuple[
            npt.NDArray[np.int64],
            npt.NDArray[np.int64],
            npt.NDArray[np.int64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
        ]
    ],
    elements: npt.NDArray[np.integer[Any]],
    ei: npt.NDArray[np.integer[Any]],
    ci: npt.NDArray[np.integer[Any]],
    fc: npt.NDArray[np.float64],
    det: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
    """Return a full scan's signed corner factors, reusing screened ones.

    The screened call of the SAME apply_dc_impulse already ran LAPACK on
    its candidate corners. Batched NumPy SVD factors every 3x3 matrix
    separately, so a matrix's factors do not depend on its batch. Reuse is
    accepted only for the same element slots and bit-identical F/det at the
    same (slot, corner); anything else returns None and the caller runs the
    full batch.
    """
    position = _screened_positions(screened, elements, ei, ci, fc, det)
    if position is None:
        return None
    puc, psc, pvc = screened[0][5:]
    rest = np.ones(len(ei), dtype=bool)
    rest[position] = False
    rest = np.flatnonzero(rest)
    uc = np.empty((len(ei), 3, 3))
    sc = np.empty((len(ei), 3))
    vc = np.empty((len(ei), 3, 3))
    uc[position], sc[position], vc[position] = puc, psc, pvc
    if len(rest):
        ur, sr, vr = np.linalg.svd(fc[rest])
        sign = np.where(det[rest] > 0.0, 1.0, -1.0)
        sr[:, 2] *= sign
        ur[:, :, 2] *= sign[:, None]
        uc[rest], sc[rest], vc[rest] = ur, sr, vr
    return uc, sc, vc


def dc_impulse_rows_compiled(
    vel_arr: npt.NDArray[np.float64],
    dt_step: float,
    *,
    point_rows: Callable[..., Any],
    corner_candidates: Callable[..., Any],
    cfg: "Config",
    tables: "DistortionReferenceTables",
    state: "DistortionControlState",
    n_verts: int,
    svd: "GpSvd",
    Minv_arr: npt.NDArray[np.float64],
    cells: "CellActivity",
    gp_counts: npt.NDArray[np.int64],
    mat_idx_gp: npt.NDArray[np.int32],
    u_h: "ArrayField | NodalField",
    check_all: bool = False,
    _fixed_start: list[
        _ScanPrefilter
        | tuple[
            npt.NDArray[np.int64],
            npt.NDArray[np.int64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
        ]
    ]
    | None = None,
    _screened: list[Any] | None = None,
) -> "tuple[PackedImpulseRows, npt.NDArray[np.int64], bool]":
    """History/screening adapter; one native row batch for GPs and corners.

    Corner LAPACK is deliberately unchanged: substituting the constitutive
    Jacobi SVD would be a separate numerical change at active-set
    boundaries. `_screened` (dc_fast_rows only) is a private per-apply
    holder: the screened call deposits its signed candidate factors, a
    complete scan reuses them.
    """
    from imppy.regncontrol.kernels import PackedImpulseRows

    if svd.S[0] is None:
        return PackedImpulseRows.concatenate([]), np.empty(0, np.int64), False
    s3 = svd.S[0][:, 2]
    existing = np.repeat(np.asarray(cells.array) > 0.0, gp_counts)
    element_mask, point_mask = dc_masks(cfg, tables, mat_idx_gp)
    if point_mask is not None:
        existing &= point_mask
    previous = state.point_stretch_prev[0]
    if previous is not None:
        state.stats["miss"] += int(
            np.sum((s3 < cfg.distortion.dc_r) & (previous >= cfg.distortion.dc_r_act) & existing)
        )
    state.point_stretch_prev[0] = s3.copy()
    active = float("inf") if check_all else cfg.distortion.dc_r_act
    mask = np.isfinite(s3) & (s3 < active) & existing
    idx = np.flatnonzero(mask)
    rows, owners, any_restore = [], [], False
    prepared = None

    def append(
        S: npt.NDArray[np.float64],
        U: npt.NDArray[np.float64],
        Vt: npt.NDArray[np.float64],
        grad: npt.NDArray[np.float64],
        elements: npt.NDArray[np.int64],
        counts: npt.NDArray[np.int64],
        corner: bool,
    ) -> None:
        nonlocal any_restore
        verts = tables.elverts[elements]
        offsets, vertices, ga, diagonal, target, points, restoration, lowest = point_rows(
            S, U, Vt, grad, verts, counts, vel_arr, Minv_arr, dt_step, cfg.distortion.dc_r, active
        )
        rows.append(PackedImpulseRows(offsets, vertices, ga, diagonal, target))
        owners.append(elements[points])
        any_restore |= restoration
        key = "sigma3_min_cor" if corner else "sigma3_min_run"
        state.stats[key] = min(state.stats[key], lowest)
        if corner:
            state.stats["n_rows_cor"] += len(diagonal)

    elements = tables.gp2el[idx]
    append(
        svd.S[0][idx],
        svd.U[0][idx],
        svd.Vt[0][idx],
        tables.gradN[idx],
        elements,
        tables.nvert[elements],
        False,
    )
    if cfg.distortion.dc_corner and tables.corner_gradN is not None:
        live = np.asarray(cells.array) > 0.0
        if element_mask is not None:
            live &= element_mask
        elements = np.flatnonzero(live)
        if len(elements):
            u = as_array(u_h.vec)
            # (dc_scan_prefilter) Only the rebuild factories pass
            # _fixed_start; their state is apply_dc_impulse's discarded
            # scratch.
            if (
                check_all
                and _fixed_start is not None
                and getattr(cfg.distortion, "dc_scan_prefilter", False) is True
            ):
                try:  # selection only: no state is touched before the original order below
                    held = _fixed_start[0] if _fixed_start else None
                    scan: _ScanPrefilter | None = (
                        held
                        if isinstance(held, _ScanPrefilter)
                        else _ScanPrefilter.build(
                            u, tables, elements, cfg, corner_candidates, _screened
                        )
                    )
                    need = scan.needed(vel_arr, float(dt_step), tables, elements, cfg)  # type: ignore[union-attr]
                    ei, ci = scan.ei[need], scan.ci[need]  # type: ignore[union-attr]
                except MemoryError:
                    scan = None  # optional accelerator: memory pressure takes the original path
                if scan is not None:
                    # Original order: candidates, history cleared, LAPACK,
                    # rows, history.
                    missing = np.zeros(len(scan.ei), dtype=bool)
                    if len(scan.ei):
                        uc, sc, vc, missing = scan.factors(need)
                        owners_cor = elements[ei]
                        append(
                            sc,
                            uc,
                            vc,
                            tables.corner_gradN[owners_cor, ci],
                            owners_cor,
                            tables.corner_counts[owners_cor],  # type: ignore[index]
                            True,
                        )
                    result = (
                        PackedImpulseRows.concatenate(rows),
                        np.concatenate(owners),
                        bool(any_restore),
                    )
                    # Publish/commit only after the complete row
                    # construction succeeded.
                    scan.commit(missing)
                    if not _fixed_start:
                        try:
                            _fixed_start.append(scan)
                        except MemoryError:
                            pass
                    return result
            cached = _fixed_start[0] if check_all and _fixed_start else None
            if not isinstance(cached, tuple):
                cached = None
            if cached is None:
                ei, ci, fc, det = corner_candidates(
                    u, tables.corner_gradN, tables.elverts, tables.corner_counts, elements, active
                )
            else:
                ei, ci, uc, sc, vc = cached
            if len(ei):
                if cached is None:
                    try:
                        reused = (
                            _reuse_screened_corner_svd(_screened, elements, ei, ci, fc, det)
                            if check_all and _screened is not None
                            else None
                        )
                    except MemoryError:
                        # optional accelerator: memory pressure takes the
                        # original full SVD
                        reused = None
                    if reused is not None:
                        uc, sc, vc = reused
                    else:
                        uc, sc, vc = np.linalg.svd(fc)
                        sign = np.where(det > 0.0, 1.0, -1.0)
                        sc[:, 2] *= sign
                        uc[:, :, 2] *= sign[:, None]
                    if not check_all and _screened is not None:
                        # Private to this apply; never published to
                        # history.
                        _screened[:] = [(elements, ei, ci, fc, det, uc, sc, vc)]
                    if check_all and _fixed_start is not None:
                        # Retain exact native indices and signed factors;
                        # never sign twice or synthesize the corner set.
                        try:
                            prepared = (ei, ci, uc, sc, vc)
                        except MemoryError:
                            pass  # Optional retention cannot add a refusal.
                owners_cor = elements[ei]
                append(
                    sc,
                    uc,
                    vc,
                    tables.corner_gradN[owners_cor, ci],
                    owners_cor,
                    tables.corner_counts[owners_cor],  # type: ignore[index]
                    True,
                )
    result = PackedImpulseRows.concatenate(rows), np.concatenate(owners), bool(any_restore)
    if prepared is not None:
        # Publish only after the complete original row construction
        # succeeded.
        try:
            _fixed_start.append(prepared)  # type: ignore[union-attr]
        except MemoryError:
            pass
    return result


def book_impulse_energy(
    dke: float, *, restoring: bool, stats: dict[str, float], energy_transfers: "EnergyTransfers"
) -> None:
    """Book KE_before - KE_after [J] with gross injection evidence."""
    energy_transfers.dc += dke
    if dke < 0.0:
        stats["KEinj_dc"] -= dke
        if not restoring:
            stats["ke_gain_events"] += 1


def apply_dc_impulse(
    vel_arr: npt.NDArray[np.float64],
    dt_step: float,
    fint_arr: npt.NDArray[np.float64] | None = None,
    rhs_dbg_arr: npt.NDArray[np.float64] | None = None,
    *,
    cfg: "Config",
    tables: "DistortionReferenceTables",
    state: "DistortionControlState",
    n_verts: int,
    svd: "GpSvd",
    Minv_arr: npt.NDArray[np.float64],
    mlump_arr: npt.NDArray[np.float64],
    cells: "CellActivity",
    gp_counts: npt.NDArray[np.int64],
    mat_idx_gp: npt.NDArray[np.int32],
    u_h: "ArrayField | NodalField",
    monf: TextIO,
    step: int,
    time: float,
    energy_transfers: "EnergyTransfers",
    parallel: "DistributedRegnControl | None" = None,
    kernels: "RegnControlKernels | None" = None,
    cell_guard: "CellAdmissibility | None" = None,
    momentum: "MomentumAccount | None" = None,
) -> None:
    """Mass-metric unilateral projection, with globally coupled MPI sweeps.

    Serial retains its row order. MPI sweeps independent element colours,
    synchronises shared velocities after every colour, then checks every
    KKT row against the final state. Energy/work sums count owned DOFs
    only. The routine returns None; failure is reported through
    state.pgs_fail and state.pgs_forensic. Callers must inspect those flags
    before accepting any trial velocity or work state and own full-step
    rollback/invalidation.
    """
    from contextlib import nullcontext

    from imppy.mpi.distributed import collective_phase
    from imppy.regncontrol.cell_impulse import CellImpulseTrial, project_impulses
    from imppy.regncontrol.kernels import PackedImpulseRows, pack_impulse_rows, python_kernels

    kernels = python_kernels() if kernels is None else kernels
    prior = dict(state.stats)
    previous_gp = state.point_stretch_prev[0]

    rebuild_rows = None
    screened_rows = None
    # The flag combines exact agreement lanes and reuses factors only for
    # the same represented corner map within this invocation.
    fast_rows = getattr(cfg.distortion, "dc_fast_rows", False) is True
    fused = fast_rows and parallel is not None
    if fast_rows and cfg.distortion.dc_corner and tables.corner_gradN is not None:
        capability = getattr(kernels.impulse_rows, "_screened_reuse", None)
        # A copied attribute must not bypass a supported custom row
        # callback.
        if (
            isinstance(capability, tuple)
            and len(capability) == 2
            and capability[0] is kernels.impulse_rows
        ):
            try:
                screened_rows, rebuild_rows = capability[1]()
            except MemoryError:
                screened_rows = rebuild_rows = None

    def build_rows(
        velocity: npt.NDArray[np.float64],
        working_state: "DistortionControlState",
        check_all: bool = False,
    ) -> "tuple[PackedImpulseRows | list[Any], list[Any] | npt.NDArray[np.int64], bool]":
        row_kernel: Callable[
            ...,
            tuple[PackedImpulseRows | list[Any], list[Any] | npt.NDArray[np.int64], bool],
        ] = (
            rebuild_rows
            if check_all and rebuild_rows is not None
            else screened_rows
            if not check_all and screened_rows is not None
            else kernels.impulse_rows
        )
        return row_kernel(
            velocity,
            dt_step,
            cfg=cfg,
            tables=tables,
            state=working_state,
            n_verts=n_verts,
            svd=svd,
            Minv_arr=Minv_arr,
            cells=cells,
            gp_counts=gp_counts,
            mat_idx_gp=mat_idx_gp,
            u_h=u_h,
            check_all=check_all,
        )

    def rebuild(
        velocity: npt.NDArray[np.float64],
    ) -> "tuple[PackedImpulseRows | list[Any], list[Any] | npt.NDArray[np.int64]]":
        nonlocal rebuild_rows
        scratch = DistortionControlState([previous_gp], prior.copy(), [None], [0], [None], [None])
        if rebuild_rows is None:
            rebuild_rows = kernels.impulse_rows
            capability = getattr(rebuild_rows, "_fixed_start_rebuild", None)
            # functools.wraps copies attributes. A copied factory must
            # never bypass the actual custom row callback that owns this
            # invocation.
            if (
                cfg.distortion.dc_corner
                and tables.corner_gradN is not None
                and isinstance(capability, tuple)
                and len(capability) == 2
                and capability[0] is rebuild_rows
            ):
                try:
                    rebuild_rows = capability[1]()
                except MemoryError:
                    pass
        more, owners, _ = build_rows(velocity, scratch, check_all=True)
        return more, owners

    with (
        collective_phase(parallel.comm, "DC constraint rows")
        if parallel is not None
        else nullcontext()
    ):
        rows, row_elements, _any_restore = build_rows(vel_arr, state)
        packed = pack_impulse_rows(rows)
        # Built-in reference rows are private to this invocation. Share
        # their normalized operator with projection; custom callbacks keep
        # re-packing.
        if kernels.impulse_rows is dc_impulse_rows_reference and screened_rows is None:
            rows = PackedImpulseRows(*packed)
        cell_trial = None
        if cell_guard is not None:
            activity = np.asarray(cells.array)
            element_mask, _ = dc_masks(cfg, tables, mat_idx_gp)
            if element_mask is not None:
                activity = np.where(element_mask, activity, 0.0)
            cell_trial = CellImpulseTrial(
                cell_guard, kernels, as_array(u_h.vec), activity, Minv_arr, dt_step
            )
    state.active_count[0] = len(rows)
    if parallel is not None:
        local_counts = [
            len(rows),
            state.stats["miss"] - prior["miss"],
            state.stats["n_rows_cor"] - prior["n_rows_cor"],
        ]
        if fused:
            # The Boolean's nonzero binary64 SUM has the same truth value
            # as the separate agreement; retain each route's original
            # packet.
            local_counts.append(float(bool(_any_restore)))
        counts = parallel.sum(np.asarray(local_counts, dtype=float))
        state.active_count[0] = int(counts[0])
        _any_restore = bool(counts[3] > 0.0) if fused else parallel.agree(_any_restore)
        for key, delta in zip(("miss", "n_rows_cor"), counts[1:3]):
            state.stats[key] = prior[key] + int(delta)
        min_keys = ("sigma3_min_run", "sigma3_min_cor")
        minima = parallel.minimum(np.asarray([state.stats[key] for key in min_keys]))
        for key, value in zip(min_keys, minima):
            state.stats[key] = float(value)
    if not state.active_count[0] and cell_trial is None:
        return
    if parallel is None:
        av = np.arange(n_verts) if cell_trial is not None else np.unique(packed[1])
    before_all = vel_arr.copy() if parallel is not None else None

    def _ke(velocity: npt.NDArray[np.float64]) -> float:
        if parallel is not None:
            return 0.5 * parallel.owned_dot(mlump_arr, velocity**2)
        return 0.5 * float(
            np.sum(
                mlump_arr[av]
                * (
                    velocity[av] ** 2
                    + velocity[av + n_verts] ** 2
                    + velocity[av + 2 * n_verts] ** 2
                )
            )
        )

    ke_pre = _ke(vel_arr) if parallel is None else None
    if parallel is None:
        _vx0 = vel_arr[av].copy()
        _vy0 = vel_arr[av + n_verts].copy()
        _vz0 = vel_arr[av + 2 * n_verts].copy()
    solution = project_impulses(
        vel_arr,
        Minv_arr,
        rows,
        row_elements,
        dt=dt_step,
        cfg=cfg,
        kernels=kernels,
        parallel=parallel,
        cell_trial=cell_trial,
        rebuild=rebuild,
    )
    lam = solution.multipliers
    _prim, _comp, _rmax = solution.primal, solution.complementarity, solution.residual
    state.active_count[0] = len(solution.rows)
    extra_restoration = solution.restoration
    n_cell = solution.cell_rows
    if fused:
        counts = parallel.sum(  # type: ignore[union-attr]
            np.array([state.active_count[0], n_cell, float(bool(extra_restoration))], dtype=float)
        )
        state.active_count[0], n_cell = map(int, counts[:2])
        extra_restoration = bool(counts[2] > 0.0)
    elif parallel is not None:
        state.active_count[0], n_cell = map(
            int, parallel.sum(np.array([state.active_count[0], n_cell]))
        )
        extra_restoration = parallel.agree(extra_restoration)
    _any_restore |= extra_restoration
    if cell_trial is not None:
        state.stats["cell_rows_max"] = max(state.stats.get("cell_rows_max", 0), n_cell)
        state.stats["cell_passes_max"] = max(state.stats.get("cell_passes_max", 0), solution.passes)
        state.stats["cell_steps"] = state.stats.get("cell_steps", 0) + int(n_cell > 0)
    # Retain residuals of the finite constraint solve for acceptance
    # reporting.
    state.stats["pgs_sweeps_max"] = max(state.stats.get("pgs_sweeps_max", 0), solution.sweeps)
    state.stats["pgs_primal_max"] = max(state.stats.get("pgs_primal_max", 0.0), _prim)
    state.stats["pgs_comp_max"] = max(state.stats.get("pgs_comp_max", 0.0), _comp)
    state.stats["pgs_resid_max"] = max(state.stats.get("pgs_resid_max", 0.0), _rmax)
    if solution.failure is not None:
        state.stats["pgs_overflow"] += 1
        state.pgs_fail[0] = "DC: " + str(solution.failure)
        state.pgs_forensic[0] = ("DC", solution.failure, f"max_projected_residual={_rmax:.6e}")
        state.point_stretch_prev[0] = previous_gp
        return
    if not state.active_count[0]:
        return
    nonfinite = not np.all(np.isfinite(vel_arr))
    lam_global = None
    if fused:
        maxima = parallel.maximum(np.array([float(bool(nonfinite)), float(lam.max(initial=0.0))]))  # type: ignore[union-attr]
        nonfinite, lam_global = bool(maxima[0] > 0.0), float(maxima[1])
    elif parallel is not None:
        nonfinite = parallel.agree(nonfinite)
    if nonfinite:
        state.pgs_fail[0] = "DC_NONFINITE_VELOCITY: nonfinite velocity after the DC impulse solve"
        state.pgs_forensic[0] = (
            "DC",
            "DC_NONFINITE_VELOCITY",
            "nonfinite velocity after the DC impulse solve",
        )
    if parallel is not None:
        # The existing row-count SUM made this success/nonempty branch
        # uniform. Mass/owners are fixed during the solve; before_all owns
        # the exact v*.
        ke_pre = _ke(before_all)  # type: ignore[arg-type]
    dke = ke_pre - _ke(vel_arr)  # type: ignore[operator]
    # Restoration can legitimately inject KE; a non-restoring projection is
    # nonexpansive in the mass norm apart from numerical solve/roundoff
    # error. Both have signed work and independently retained injection
    # magnitude. The raw kinetic loss and the accepted-drift cross work are
    # distinct. With fixed mass/free DOFs and endpoint-trapezoid work, the
    # staggered energy identity including H_n=(dt_previous/2)*F_n.v_in
    # requires (dt_step/2)*F_n.delta_v beside dke. The pending
    # half-difference represents that work, retaining the existing
    # force-product arithmetic. The driver's effective internal force
    # includes minus contact history; wxc therefore contains the damper,
    # not the whole contact force. Scaling it by the FOLLOWING dt would
    # misprice this already completed drift. Stash the common pending tuple
    # until the driver's closure phase; keep signed work, without
    # interpreting the correction as dissipation or a general nonlinear
    # stability/passivity proof.
    if parallel is not None and (fint_arr is not None or rhs_dbg_arr is not None):
        velocity_delta = vel_arr - before_all  # type: ignore[operator]
    # Reuse the private pre-solve component copies for both force products.
    # Fill lazily to retain the original gather/subtract/dot/add error
    # ordering.
    serial_delta_ready = (
        [False, False, False]
        if parallel is None
        and fint_arr is not None
        and rhs_dbg_arr is not None
        and not nonfinite
        and type(vel_arr) is np.ndarray
        and vel_arr.dtype == np.float64
        and all(
            type(arr) is np.ndarray and arr.dtype == np.float64 and arr.shape == vel_arr.shape
            for arr in (fint_arr, rhs_dbg_arr)
        )
        else None
    )

    if serial_delta_ready is not None:

        def _component_delta(
            axis: int, previous: npt.NDArray[np.float64]
        ) -> npt.NDArray[np.float64]:
            if not serial_delta_ready[axis]:
                indices = av if axis == 0 else av + axis * n_verts
                np.subtract(vel_arr[indices], previous, out=previous)
                serial_delta_ready[axis] = True
            return previous

    def _dvdot(arr: npt.NDArray[np.float64]) -> float:
        if parallel is not None:
            return dt_step * parallel.owned_dot(arr, velocity_delta)
        if serial_delta_ready is not None:
            return dt_step * float(
                np.dot(arr[av], _component_delta(0, _vx0))
                + np.dot(arr[av + n_verts], _component_delta(1, _vy0))
                + np.dot(arr[av + 2 * n_verts], _component_delta(2, _vz0))
            )
        return dt_step * float(
            np.dot(arr[av], vel_arr[av] - _vx0)
            + np.dot(arr[av + n_verts], vel_arr[av + n_verts] - _vy0)
            + np.dot(arr[av + 2 * n_verts], vel_arr[av + 2 * n_verts] - _vz0)
        )

    wx_fint = _dvdot(fint_arr) if fint_arr is not None else 0.0
    wx_rhs = _dvdot(rhs_dbg_arr) if rhs_dbg_arr is not None else 0.0
    book_impulse_energy(
        dke, restoring=_any_restore, stats=state.stats, energy_transfers=energy_transfers
    )
    if momentum is not None:
        momentum.dc_impulses(solution.rows, lam, Minv_arr)
    # arm the deferred cross-term (wxc = dt*f_con.dv = wxr + wxf since rhs
    # = f_con - f_int)
    state.pending_work_cross_terms[0] = (wx_rhs + wx_fint, wx_fint, dt_step)
    if cfg.debug.dc_debug:
        monf.write(
            f"# DCDBG step={step} dke={dke:.9e} wxf={wx_fint:.9e} "
            f"wxr={wx_rhs:.9e} nrows={state.active_count[0]}\n"
        )
    lam_max = float(lam.max(initial=0.0))
    if lam_global is not None:
        lam_max = lam_global
    elif parallel is not None:
        lam_max = float(parallel.maximum(lam_max))
    state.stats["lam_max"] = max(state.stats["lam_max"], lam_max)
    if not state.stats["first_logged"]:
        monf.write(
            f"# DCIMP first activation t={time:.6e} step={step} rows={state.active_count[0]}\n"
        )
        monf.flush()
        state.stats["first_logged"] = True


# -------------------------------------------------------------------------
# Singular-stretch log barrier and its Gauss-point field update.
# -------------------------------------------------------------------------
# IPC-form log barrier b(d) on d = sigma_i - cfg.distortion.dc_r, support d
# < dhat: b(dhat)=b'(dhat)=b''(dhat)=0 (C^2 activation — force and dt
# stiffness switch on continuously). These identities follow directly from
# the derivatives below; the CORNER_FORCE corner-gap penalty is a different
# law.


def _dc_b(d: npt.NDArray[np.float64], dhat: float) -> npt.NDArray[np.float64]:
    return -((d - dhat) ** 2) * np.log(d / dhat)  # type: ignore[no-any-return]


def _dc_bp(d: npt.NDArray[np.float64], dhat: float) -> npt.NDArray[np.float64]:
    return -(2.0 * (d - dhat) * np.log(d / dhat) + (d - dhat) ** 2 / d)  # type: ignore[no-any-return]


def _dc_bpp(d: npt.NDArray[np.float64], dhat: float) -> npt.NDArray[np.float64]:
    return -(2.0 * np.log(d / dhat) + 2.0 * (d - dhat) / d + (d - dhat) * (d + dhat) / d**2)


def _validate_barrier_parameters(cfg: "Config", dhat: float) -> None:
    r, active, floor = cfg.distortion.dc_r, cfg.distortion.dc_r_act, cfg.distortion.dc_d_floor
    if not all(math.isfinite(x) for x in (r, active, floor, dhat)) or not (
        0.0 <= r < active and 0.0 < floor < dhat
    ):
        raise ValueError("invalid barrier parameters")


def update_dc_fields(
    *,
    cfg: "Config",
    state: "DistortionControlState",
    cells: "CellActivity",
    dc_kappa_gp: npt.NDArray[np.float64] | None,
    pdc_gf: "tuple[ArrayField, ...]",
    dhat: float,
    mgp_diag: npt.NDArray[np.float64],
    gp_counts: npt.NDArray[np.int64],
    svd: "GpSvd",
    parallel: "DistributedRegnControl | None" = None,
    kernels: "RegnControlKernels | None" = None,
    body_labels: npt.ArrayLike | None = None,
    cell_mask: npt.NDArray[np.bool_] | None = None,
) -> None:
    """Update local barrier tensors and globally reduced counts/bounds.

    Under MPI, every rank participates. active_count is global, while
    had_force remains local to clear that rank's old point fields. A global
    force/work branch must use active_count rather than the local flag.
    """
    from contextlib import nullcontext

    from imppy.mpi.distributed import collective_phase
    from imppy.regncontrol.kernels import python_kernels

    kernels = python_kernels() if kernels is None else kernels
    prior_floor = state.n_floor[0]
    with (
        collective_phase(parallel.comm, "DC barrier fields")
        if parallel is not None
        else nullcontext()
    ):
        if dc_kappa_gp is None:
            raise ValueError("active distortion control requires point stiffnesses")
        mask = cell_mask if cell_mask is not None else dc_body_mask(cfg, body_labels)
        control_cells = selected_activity(cells, mask)
        kernels.barrier_fields(
            cfg=cfg,
            state=state,
            cells=control_cells,
            dc_kappa_gp=dc_kappa_gp,
            pdc_gf=pdc_gf,
            dhat=dhat,
            mgp_diag=mgp_diag,
            gp_counts=gp_counts,
            svd=svd,
        )
    if parallel is not None:
        active, floors, potential = parallel.sum(
            np.asarray(
                [state.active_count[0], state.n_floor[0] - prior_floor, state.barrier_potential[0]],
                dtype=float,
            )
        )
        state.active_count[0] = int(active)
        state.n_floor[0] = prior_floor + int(floors)
        state.dt_factor[0] = float(parallel.minimum(state.dt_factor[0]))
        # MPI MAX need not propagate NaN. Any invalid local stiffness ratio
        # must yield the same unusable global bound, without an extra
        # collective.
        stiffness_ratio = float(state.barrier_stiffness_ratio[0])
        state.barrier_stiffness_ratio[0] = float(
            parallel.maximum(stiffness_ratio if math.isfinite(stiffness_ratio) else math.inf)
        )
        state.barrier_potential[0] = float(potential)
        # had_force stays LOCAL: it controls clearing of local GP fields.


def update_dc_fields_compiled(
    *,
    evaluate: Callable[
        ...,
        tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], float, float, int],
    ],
    cfg: "Config",
    state: "DistortionControlState",
    cells: "CellActivity | SimpleNamespace",
    dc_kappa_gp: npt.NDArray[np.float64],
    pdc_gf: "tuple[ArrayField, ...]",
    dhat: float,
    mgp_diag: npt.NDArray[np.float64],
    gp_counts: npt.NDArray[np.int64],
    svd: "GpSvd",
) -> None:
    _validate_barrier_parameters(cfg, dhat)
    if svd.S[0] is None:
        return update_dc_fields_reference(
            cfg=cfg,
            state=state,
            cells=cells,
            dc_kappa_gp=dc_kappa_gp,
            pdc_gf=pdc_gf,
            dhat=dhat,
            mgp_diag=mgp_diag,
            gp_counts=gp_counts,
            svd=svd,
        )
    idx, P, potential, ratio, floors = evaluate(
        svd.S[0],
        svd.U[0],
        svd.Vt[0],
        dc_kappa_gp,
        mgp_diag,
        np.repeat(np.asarray(cells.array), gp_counts),
        cfg.distortion.dc_r,
        cfg.distortion.dc_r_act,
        cfg.distortion.dc_d_floor,
        dhat,
    )
    if len(idx) or state.had_force[0]:
        for k, gf in enumerate(pdc_gf):
            a = as_array(gf.vec)
            a[:] = 0.0
            a[idx] = P[:, k // 3, k % 3]
    state.active_count[0] = len(idx)
    state.n_floor[0] += floors
    state.had_force[0] = bool(len(idx))
    state.barrier_potential[0] = potential
    state.barrier_stiffness_ratio[0] = ratio
    state.dt_factor[0] = 1.0 / math.sqrt(1.0 + ratio)
    state.force_point_ids[0] = np.asarray(idx, dtype=np.int64)


def update_dc_fields_reference(
    *,
    cfg: "Config",
    state: "DistortionControlState",
    cells: "CellActivity | SimpleNamespace",
    dc_kappa_gp: npt.NDArray[np.float64],
    pdc_gf: "tuple[ArrayField, ...]",
    dhat: float,
    mgp_diag: npt.NDArray[np.float64],
    gp_counts: npt.NDArray[np.int64],
    svd: "GpSvd",
) -> None:
    """Set force-generating barrier tensors from the cached current SVD.

    Pdc stores minus the potential's deformation gradient and enters the
    control load with a positive assembly sign. Also refresh the potential,
    stiffness ratio and activity/floor counters. Endpoint fields feed the
    next force phase, like the constitutive stress.
    """
    _validate_barrier_parameters(cfg, dhat)
    if svd.S[0] is None:
        for gf in pdc_gf:
            gf.vec[:] = 0.0
        state.active_count[0], state.barrier_potential[0], state.barrier_stiffness_ratio[0] = (
            0,
            0.0,
            0.0,
        )
        state.dt_factor[0], state.had_force[0] = 1.0, False
        state.force_point_ids[0] = np.empty(0, dtype=np.int64)
        return
    # THE ACTIVITY CONTRACT : the barrier acts at the points of
    # EXISTING elements (activity > 0). The assembly scales its PK1 by the
    # activity in assemble_piola, so the potential below carries the
    # same weight and stays conjugate to the force; the dt ratio k_dc/kappa
    # is scale-free.
    _a_gp = np.repeat(np.asarray(cells.array, dtype=float), gp_counts)
    ca = _a_gp > 0.0
    S = svd.S[0]  # (n,3) singular values, descending
    act_any = ca & np.isfinite(S[:, 2]) & (S[:, 2] < cfg.distortion.dc_r_act)
    state.active_count[0] = int(act_any.sum())
    if state.active_count[0] == 0:
        if state.had_force[0]:
            for _g in pdc_gf:
                _g.vec[:] = 0.0
            state.had_force[0] = False
        state.dt_factor[0] = 1.0
        state.barrier_potential[0] = 0.0
        state.barrier_stiffness_ratio[0] = 0.0
        state.force_point_ids[0] = np.empty(0, dtype=np.int64)
        return
    idx = np.where(act_any)[0]
    kap = dc_kappa_gp[idx]
    P = np.zeros((idx.size, 3, 3))
    phi = np.zeros(idx.size)
    s_max = np.zeros(idx.size)
    d_min = np.full(idx.size, dhat)
    n_floor = 0
    for mode in (0, 1, 2):
        sig = S[idx, mode]
        m_act = sig < cfg.distortion.dc_r_act
        if not np.any(m_act):
            continue
        d_raw = sig[m_act] - cfg.distortion.dc_r
        n_floor += int((d_raw < cfg.distortion.dc_d_floor).sum())
        d = np.maximum(d_raw, cfg.distortion.dc_d_floor)
        s_dc = -kap[m_act] * _dc_bp(d, dhat)  # >= 0 [Pa]
        u = svd.U[0][idx][m_act][:, :, mode]
        v = svd.Vt[0][idx][m_act][:, mode, :]
        P[m_act] += s_dc[:, None, None] * (u[:, :, None] * v[:, None, :])
        # Constant force below d_floor requires a linear potential
        # extension, not a clipped constant energy. Value and derivative
        # are continuous.
        phi[m_act] += kap[m_act] * (_dc_b(d, dhat) + _dc_bp(d, dhat) * (d_raw - d))
        s_max[m_act] = np.maximum(s_max[m_act], s_dc)
        d_min[m_act] = np.minimum(d_min[m_act], d)
    state.n_floor[0] += n_floor
    for k, _g in enumerate(pdc_gf):
        a = as_array(_g.vec)
        a[:] = 0.0
        a[idx] = P[:, k // 3, k % 3]
    state.had_force[0] = True
    # Spectral rotation stiffness grows as 1/sigma_3 even below
    # cfg.distortion.dc_r.
    k_dc = kap * _dc_bpp(d_min, dhat) + s_max / np.maximum(S[idx, 2], np.finfo(float).tiny)
    _ratio = max(float(np.max(k_dc / kap)), 0.0)
    state.dt_factor[0] = 1.0 / math.sqrt(1.0 + _ratio)
    state.barrier_stiffness_ratio[0] = _ratio
    state.barrier_potential[0] = float(np.sum(phi * mgp_diag[idx] * _a_gp[idx]))
    state.force_point_ids[0] = np.asarray(idx, dtype=np.int64)
