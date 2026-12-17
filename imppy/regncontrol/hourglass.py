"""Hourglass control for the one-point element.

The one-point element (model.irs_order = 0) integrates every cell at a
single point with the Flanagan-Belytschko uniform gradient B0_a = (1/V0)
int grad N_a dV over the reference cell and its exact reference volume V0.
Its stress sees only the cell's mean deformation, so nodal velocity fields
orthogonal to every linear field -- the hourglass modes: 4 per direction on
a hexahedron, 2 on a wedge, none on a tetrahedron -- produce no stress.
This module resists them.

Base vectors. For a cell type with n vertices, the hourglass space is the
orthogonal complement in R^n of the nodal values of {1, xi, eta, zeta} at
the reference corners (in the cell's local vertex order). It is built
numerically and scaled so that its basis vectors have mean square entry
one: on a hexahedron that is exactly the span of the classical +-1 vectors
xi*eta, eta*zeta, zeta*xi, xi*eta*zeta; on a wedge it is the span of
zeta*(L1 - 1/3), zeta*(L2 - 1/3). The force depends on the space only, not
on the basis chosen.

Projection. With current nodal positions x_a, F^ = sum_a x_a (x) B0_a and
b^_a = F^-T B0_a, so that sum_a x_a (x) b^_a = I and sum_a b^_a = 0. The
projected vectors gamma_alpha = h_alpha - sum_i (h_alpha · x_i) b^_i are
then exactly orthogonal to constants and to every field linear in the
CURRENT coordinates: a rigid motion or a homogeneous deformation rate gives
no hourglass rate. The volume-averaged reference gradients make F^ the mean
deformation gradient. Its determinant need not equal the volume average of
det(F): hourglass deformation can change the integrated cell volume without
changing F^. The independent whole-cell check tests the full vertex-defined
map.

Viscous law (Flanagan & Belytschko 1981). Hourglass rates q_alpha = sum_a
gamma_alpha,a v_a (a 3-vector per mode); nodal forces f_a = -a_h sum_alpha
gamma_alpha,a q_alpha with a_h = c_hg rho_h c V_h^(2/3) / 4, J_h = det(F^),
V_h = |J_h| V0 and rho_h = rho0/|J_h|. These are mean-map scales, not an
independent integrated-volume measurement. c is the dilatational wave
speed, and c_hg is the conventional constant HG_VISCOUS_COEFFICIENT (0.1).
It is a constant of the code, not a configuration key, and runs report
VISCOUS_HOURGLASS_CONTROL in model_scope; the physical stabilization
(Belytschko-Bindeman) replaces it with no free parameter. The forces are
self-equilibrated (sum_a f_a = 0) and moment-free (sum_a x_a x f_a = 0) by
the two identities above, and dissipative: the power -sum_a f_a · v_a = a_h
sum_alpha |q_alpha|^2 >= 0.

Physical law (regularization.hourglass_control = 'physical'): on hexahedra,
the elastic-plastic assumed-strain stabilization of
imppy/regncontrol/hourglass_physical.py -- a coupled stiffness from the
material card (exact on rectangular cells, skew-sensitive), a plastic limit
from the cell's current flow stress, and a history of 12 corotational
stress amplitudes per hexahedron, carried here. Wedges, whose modes that
derivation does not cover, keep the viscous law above.

Pure arrays: no FEM assembly and no communication. The caller passes
CUMULATED nodal displacement and velocity and publishes the returned local
partials as it does the internal force.
"""

from collections.abc import Sequence
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from typing import TypedDict

    from imppy.constitutive.material import J2Material
    from imppy.constitutive.runtime import ConstitutiveRuntime, DamageSetup
    from imppy.fem.fields import ArrayField, ArrayVector, NumpyVec, SerialField
    from imppy.fem.runtime import PreparedKinematics
    from imppy.regncontrol.hourglass_material import MaterialHourglass
    from imppy.regncontrol.kernels import RegnControlKernels

    class _GroupData(TypedDict):
        cells: npt.NDArray[np.int64]
        verts: npt.NDArray[np.int64]
        X: npt.NDArray[np.float64]
        bullet: npt.NDArray[np.bool_]
        B0: npt.NDArray[np.float64]
        V0: npt.NDArray[np.float64]
        base: npt.NDArray[np.float64]
        h: npt.NDArray[np.float64]
        physical: bool
        material: bool

    class _Group(_GroupData, total=False):
        """Each mode adds its own fields to the group."""

        points: npt.NDArray[np.int64]
        A0: npt.NDArray[np.float64]
        G8: npt.NDArray[np.float64]
        runtime: MaterialHourglass | None
        mu: npt.NDArray[np.float64]
        nu: npt.NDArray[np.float64]
        C: npt.NDArray[np.float64]
        Cinv: npt.NDArray[np.float64]
        S: npt.NDArray[np.float64]
        scale: npt.NDArray[np.float64]
        stored: npt.NDArray[np.float64]
        viscous_state: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]
        cache: tuple[
            npt.NDArray[np.bool_], npt.NDArray[np.float64], tuple[npt.NDArray[np.float64], ...]
        ]

    class _MaterialHook(TypedDict):
        promote: npt.NDArray[np.bool_]
        allow: npt.NDArray[np.bool_]
        active: npt.NDArray[np.bool_]
        staged: npt.NDArray[np.bool_]
        s_old: npt.NDArray[np.float64]
        failed: str | None


def as_array_of(
    gf_or_vec: "ArrayField | SerialField | ArrayVector | NumpyVec",
) -> npt.NDArray[np.float64]:
    """Return the numpy view of a field vector (component-major layout)."""
    from imppy.fem.fields import ArrayField, SerialField, as_array

    return as_array(
        gf_or_vec.vec
        if isinstance(gf_or_vec, (ArrayField, SerialField)) or hasattr(gf_or_vec, "vec")
        else gf_or_vec
    )


def _material_point_kinematics(
    record: "PreparedKinematics",
    points: npt.NDArray[np.int64],
    record_points: npt.ArrayLike,
    required: npt.NDArray[np.bool_],
) -> tuple[npt.NDArray[np.float64], ...]:
    """Align a compact geometry record with the material group's points.

    Only unused rows may retain the removal operator's identity
    placeholders. The force still evaluates the full group, including its
    inactive point state.
    """
    record_points = np.asarray(record_points)
    if (
        record_points.ndim != 1
        or record_points.dtype.kind not in "iu"
        or np.any(record_points < 0)
        or np.any(record_points[1:] <= record_points[:-1])
    ):
        raise ValueError(
            "material hourglass: record points must be sorted unique nonnegative indices"
        )
    values = tuple(np.asarray(getattr(record, name)) for name in ("F", "cofactor", "determinant"))
    if (
        values[0].shape != (len(record_points), 3, 3)
        or values[1].shape != values[0].shape
        or values[2].shape != (len(record_points),)
    ):
        raise ValueError("material hourglass: compact geometry must match its record points")
    rows = np.searchsorted(record_points, points)
    present = rows < len(record_points)
    present[present] = record_points[rows[present]] == points[present]
    if np.any(required & ~present):
        raise ValueError("material hourglass: compact geometry is missing an active point")
    F = np.tile(np.eye(3), (len(points), 1, 1))
    cof, J = F.copy(), np.ones(len(points))
    for destination, source in zip((F, cof, J), values):
        destination[present] = source[rows[present]]
    return F, cof, J


def _physical_law() -> ModuleType:
    # imported at use: imppy/regncontrol/hourglass_physical.py builds on
    # projected_vectors below
    from imppy.regncontrol import hourglass_physical

    return hourglass_physical


HG_VISCOUS_COEFFICIENT = 0.1


def hourglass_basis(reference_corners: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return the (m, n) hourglass base vectors for reference_corners.

    The orthogonal complement of span{1, xi, eta, zeta} at the corners, an
    orthonormal basis scaled by sqrt(n) (mean square entry one).
    Deterministic: the same corners give the same bits on every rank.
    """
    corners = np.asarray(reference_corners, dtype=float)
    n = corners.shape[0]
    linear = np.column_stack([np.ones(n), corners])  # (n, 4)
    q, _ = np.linalg.qr(linear, mode="complete")  # first 4 columns span `linear`
    rank = int(np.linalg.matrix_rank(linear))
    if rank != 4:
        raise ValueError(f"hourglass_basis: reference corners span rank {rank}, expected 4")
    complement = q[:, 4:].T  # (n - 4, n), orthonormal rows
    basis: npt.NDArray[np.float64] = complement * np.sqrt(n)
    return basis


def uniform_gradient(
    points_weights_gradients: tuple[npt.NDArray[np.float64], ...],
) -> tuple[npt.NDArray[np.float64], float]:
    """Return a cell's weighted mean gradient B0_a and its volume V0.

    `points_weights_gradients` is (weights (nq,), gradients (nq, n, 3))
    with the weights already carrying |det J| (physical quadrature
    weights). Exact for the cell when the rule integrates det J and adj(J)
    grad_xi N exactly (2x2x2 Gauss on a straight trilinear hexahedron).
    """
    weights, gradients = points_weights_gradients
    weights = np.asarray(weights, dtype=float)
    volume = float(weights.sum())
    if not volume > 0.0:
        raise ValueError("uniform_gradient: non-positive cell volume")
    mean = np.tensordot(weights, np.asarray(gradients, dtype=float), axes=(0, 0)) / volume
    return mean, volume


# The 2x2x2 Gauss points on [0,1]^3, with the first coordinate fastest.
# Material-hourglass geometric checks use the full-integration point set.
_GAUSS01 = 0.5 + (0.5 / np.sqrt(3.0)) * np.array(
    [(a, b, c) for c in (-1, 1) for b in (-1, 1) for a in (-1, 1)], dtype=float
)


def gauss_point_gradients(X: npt.ArrayLike, corners: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return (ne, 8, n, 3) trilinear dN_a/dX at the 2x2x2 Gauss points.

    Setup only.
    """
    corners = np.asarray(corners, dtype=float)
    X = np.asarray(X, dtype=float)
    s = 2.0 * corners - 1.0
    out = np.empty((X.shape[0], len(_GAUSS01), X.shape[1], 3))
    for p, xi in enumerate(_GAUSS01):
        f = corners * xi[None, :] + (1.0 - corners) * (1.0 - xi[None, :])
        dN = np.stack(
            [s[:, 0] * f[:, 1] * f[:, 2], f[:, 0] * s[:, 1] * f[:, 2], f[:, 0] * f[:, 1] * s[:, 2]],
            axis=1,
        )
        J0 = np.einsum("eai,aj->eij", X, dN)
        out[:, p] = np.einsum("aj,ejk->eak", dN, np.linalg.inv(J0))
    return out


def _check_gauss_gradients(
    G8: npt.NDArray[np.float64],
    X: npt.NDArray[np.float64],
    corners: npt.ArrayLike,
    B0: npt.NDArray[np.float64],
) -> None:
    """Check that the 2x2x2 gradients average, |det J0|-weighted, to B0.

    Raises.
    """
    corners = np.asarray(corners, dtype=float)
    s = 2.0 * corners - 1.0
    w = np.empty((len(X), len(_GAUSS01)))
    for p, xi in enumerate(_GAUSS01):
        f = corners * xi[None, :] + (1.0 - corners) * (1.0 - xi[None, :])
        dN = np.stack(
            [s[:, 0] * f[:, 1] * f[:, 2], f[:, 0] * s[:, 1] * f[:, 2], f[:, 0] * f[:, 1] * s[:, 2]],
            axis=1,
        )
        w[:, p] = np.abs(np.linalg.det(np.einsum("eai,aj->eij", X, dN)))
    mean = np.einsum("ep,epak->eak", w, G8) / w.sum(axis=1)[:, None, None]
    scale = np.abs(B0).max(axis=(1, 2))[:, None, None]
    if not np.all(np.abs(mean - B0) <= 1e-9 * scale):
        worst = int(np.argmax(np.abs(mean - B0).max(axis=(1, 2)) / scale[:, 0, 0]))
        raise ValueError(
            "material hourglass point geometry: the 2x2x2 gradients do not average to "
            f"the one-point B0 (cell {worst} "
            f"of the group): corner table or vertex order"
        )


def _det3(M: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return (
        M[:, 0, 0] * (M[:, 1, 1] * M[:, 2, 2] - M[:, 1, 2] * M[:, 2, 1])
        - M[:, 0, 1] * (M[:, 1, 0] * M[:, 2, 2] - M[:, 1, 2] * M[:, 2, 0])
        + M[:, 0, 2] * (M[:, 1, 0] * M[:, 2, 1] - M[:, 1, 1] * M[:, 2, 0])
    )


def smallest_singular_values(F: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return each (3, 3) deformation tensor's smallest singular value.

    Closed-form eigenvalues of C = F^T F give |det F| / sqrt(lam1 lam2). No
    iterative eigensolver is used. Non-finite input gives non-finite
    output.
    """
    F = np.asarray(F, dtype=float)
    C = np.einsum("mki,mkj->mij", F, F)
    q = (C[:, 0, 0] + C[:, 1, 1] + C[:, 2, 2]) / 3.0
    p1 = C[:, 0, 1] ** 2 + C[:, 0, 2] ** 2 + C[:, 1, 2] ** 2
    p2 = (C[:, 0, 0] - q) ** 2 + (C[:, 1, 1] - q) ** 2 + (C[:, 2, 2] - q) ** 2 + 2.0 * p1
    p = np.sqrt(p2 / 6.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        B = (C - q[:, None, None] * np.eye(3)) / np.where(p > 0.0, p, 1.0)[:, None, None]
        r = np.clip(0.5 * _det3(B), -1.0, 1.0)
    phi = np.arccos(r) / 3.0
    lam1 = np.where(p > 0.0, q + 2.0 * p * np.cos(phi), q)  # largest (C = q I when p = 0)
    lam3 = np.where(p > 0.0, q + 2.0 * p * np.cos(phi + 2.0 * np.pi / 3.0), q)  # smallest
    lam2 = 3.0 * q - lam1 - lam3
    # sigma_3 = |det F| / (sigma_1 sigma_2): accurate RELATIVE to sigma_3
    # itself when one direction collapses (the eigenvalue lam3 of F^T F
    # carries an absolute error ~ eps lam1, i.e. eps sigma_1^2 / sigma_3 on
    # sigma_3); the plain sqrt(lam3) where sigma_2 is tiny too (a doubly
    # collapsed cell, far below any threshold either way)
    two = lam1 * lam2
    with np.errstate(invalid="ignore", divide="ignore"):
        by_det = np.abs(_det3(F)) / np.sqrt(np.where(two > 0.0, two, 1.0))
    return np.where(lam2 > 1e-8 * lam1, by_det, np.sqrt(np.maximum(lam3, 0.0)))


def projected_vectors(
    x: npt.NDArray[np.float64], B0: npt.NDArray[np.float64], h: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return gamma (ne, m, n): base vectors h projected against current x.

    Also returns det F^ (ne,). gamma · 1 = 0 and gamma · x_i = 0 to
    roundoff for every cell with det F^ != 0.
    """
    Fhat = np.einsum("eni,enj->eij", x, B0)  # sum_a x_a (x) B0_a
    J = _det3(Fhat)
    bhat = np.einsum("enk,ekj->enj", B0, np.linalg.inv(Fhat))  # rows: B0_a^T F^-1 = (F^-T B0_a)^T
    hx = np.einsum("mn,eni->emi", h, x)  # h_alpha · x_i
    gamma = h[None, :, :] - np.einsum("emi,eni->emn", hx, bhat)
    return gamma, J


def viscous_forces(
    x: npt.NDArray[np.float64],
    v: npt.NDArray[np.float64],
    B0: npt.NDArray[np.float64],
    V0: npt.NDArray[np.float64],
    h: npt.NDArray[np.float64],
    coefficient: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], ...]:
    """Flanagan-Belytschko viscous hourglass forces for one cell type.

    x, v: (ne, n, 3) current nodal positions and velocities; B0: (ne, n, 3)
    uniform reference gradients; V0: (ne,) reference volumes; h: (m, n)
    base vectors; coefficient: (ne,) c_hg rho0 c / 4 times the cell's
    activity. With J_h = det(F_mean), a_h = coefficient
    * (abs(J_h)*V0)^(2/3) / abs(J_h). Returns (f (ne, n, 3), power (ne,)
    >= 0, a_h (ne,), gamma (ne, m, n)).
    """
    if h.shape[0] == 0:
        ne, n = x.shape[0], x.shape[1]
        return np.zeros_like(x), np.zeros(ne), np.zeros(ne), np.zeros((ne, 0, n))
    gamma, J = projected_vectors(x, B0, h)
    volume = np.abs(J) * V0
    a_h = coefficient * np.cbrt(volume) ** 2 / np.abs(J)  # rho = rho0 / J
    q = np.einsum("emn,eni->emi", gamma, v)  # hourglass rates
    f = -a_h[:, None, None] * np.einsum("emn,emi->eni", gamma, q)
    power = a_h * np.einsum("emi,emi->e", q, q)
    return f, power, a_h, gamma


def flow_stress(
    s6: list[npt.NDArray[np.float64]],
    eqp: npt.ArrayLike,
    law: "J2Material",
    theta_star: npt.ArrayLike | None = None,
) -> npt.NDArray[np.float64]:
    """Return the current flow stress (points,) for the physical law."""
    s11, s22, s33, s12, s23, s13 = (np.asarray(c, dtype=float) for c in s6)
    vm = np.sqrt(1.5 * (s11**2 + s22**2 + s33**2 + 2.0 * (s12**2 + s23**2 + s13**2)))
    stress: npt.NDArray[np.float64] = np.maximum(
        vm, np.asarray(law.yield_stress(np.asarray(eqp, dtype=float), theta_star=theta_star))
    )
    return stress


def damping_row_bound(
    a_h: npt.NDArray[np.float64], gamma: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return (ne, n) per-node bounds of each cell's damping matrix C_e.

    Since C_e <= lambda_max(C_e) I on those nodes, the assembled rows bound
    the global spectrum after division by the nodal mass. lambda_max comes
    from the small (m, m) Gram matrix gamma gamma^T (4x4 hexahedron, 2x2
    wedge), so the bound does not depend on the basis and is exact on a
    uniform mesh (a Gershgorin row sum overestimates it about threefold and
    depends on the basis).
    """
    if gamma.shape[1] == 0:
        return np.zeros(gamma.shape[0::2])
    gram = np.einsum("emn,ekn->emk", gamma, gamma)
    lam = np.linalg.eigvalsh(gram)[:, -1]
    return np.repeat((a_h * lam)[:, None], gamma.shape[2], axis=1)


class HourglassRuntime:
    """The rank's hourglass control, by cell type (hexahedra, wedges).

    Built once from the setup tables (the one-point element's uniform
    gradients and exact volumes, the local connectivity and reference
    coordinates, the local-vertex reference corners per cell type and each
    body's rho * c_p; for the physical law also the point shear and bulk
    moduli). Every call reads CUMULATED component-major nodal displacement
    and velocity and the live cell activity, and returns LOCAL element
    partials for the caller to publish (as it does the internal force),
    plus the local viscous dissipation power. The physical groups'
    increments of the call are left in `physical_local`, local sums [J] of
    PHYSICAL_CHANNELS, each followed by its bullet share.
    """

    # the kernel's work, plastic dissipation, damage/deletion release
    # (increments of the call), stored (the level): diagnostics; the work
    # booked in numerical_work is the trapezoid of the published force
    # (DeferredWork)
    PHYSICAL_CHANNELS = ("kernel_work", "plastic", "release", "return_bias", "stored")

    def __init__(
        self,
        groups: "list[_Group]",
        n_vertices: int,
        mode: str = "viscous",
        kernels: "RegnControlKernels | None" = None,
    ) -> None:
        self.groups = groups
        self.n_vertices = int(n_vertices)
        self.mode = mode
        self.kernels = kernels
        self.rigid_bullet = False
        self.physical_local = np.zeros(2 * len(self.PHYSICAL_CHANNELS))
        # Physical mode books the whole mixed force by a deferred
        # trapezoid. Its wedges must use the same closed-interval work, not
        # a left-point power estimate, when that work is split from the
        # hexahedron account.
        self.viscous_work_local = np.zeros(2) if mode == "physical" else None

    @classmethod
    def build(
        cls,
        *,
        elverts: npt.ArrayLike,
        nvert: npt.ArrayLike,
        gradN: npt.ArrayLike,
        offsets: npt.ArrayLike,
        weights: npt.ArrayLike,
        mat_idx_el: npt.ArrayLike,
        reference_coordinates: npt.ArrayLike,
        corners_by_ndof: dict[int, npt.NDArray[np.float64]],
        rho_c_by_body: dict[int, float],
        coefficient: float = HG_VISCOUS_COEFFICIENT,
        mode: str = "viscous",
        shear_modulus: npt.ArrayLike | None = None,
        bulk_modulus: npt.ArrayLike | None = None,
        rigid_bullet: bool = False,
        kernels: "RegnControlKernels | None" = None,
    ) -> "HourglassRuntime":
        if mode not in ("viscous", "physical", "material"):
            raise ValueError(f"hourglass control mode {mode!r}")
        if mode == "physical" and (shear_modulus is None or bulk_modulus is None):
            raise ValueError("the physical hourglass law needs the point shear and bulk moduli")
        nvert = np.asarray(nvert)
        offsets = np.asarray(offsets).astype(np.int64)
        coordinates = np.asarray(reference_coordinates, dtype=float).reshape(-1, 3)
        groups = []
        for n in sorted(corners_by_ndof):
            cells = np.flatnonzero(nvert == n)
            h = np.ascontiguousarray(hourglass_basis(corners_by_ndof[n]))
            if not len(cells) or h.shape[0] == 0:
                continue
            verts = np.asarray(elverts)[cells, :n].astype(np.int64)
            base = (
                coefficient
                * np.array([rho_c_by_body[int(b)] for b in np.asarray(mat_idx_el)[cells]])
                / 4.0
            )
            group: _Group = dict(
                cells=cells,
                verts=verts,
                X=coordinates[verts],
                bullet=np.asarray(mat_idx_el)[cells] == 1,
                B0=np.asarray(gradN)[offsets[cells], :n, :].copy(),
                V0=np.asarray(weights)[offsets[cells]].copy(),
                base=base,
                h=h,
                physical=False,
                material=False,
            )
            if mode == "physical" and n == 8:
                _physical = _physical_law()
                points = offsets[cells]
                mu = np.asarray(shear_modulus, dtype=float)[points]
                kappa = np.asarray(bulk_modulus, dtype=float)[points]
                # history per cell: the UNDAMAGED stress amplitudes S, the
                # scale s = activity (1 - D) last published, and the
                # undamaged stored energy at the last evaluation (for a
                # deleted cell's release); the moduli and the compliance
                # are per-cell constants
                nu = (3.0 * kappa - 2.0 * mu) / (2.0 * (3.0 * kappa + mu))
                group.update(
                    {
                        "physical": True,
                        "points": points,
                        "h": _physical.classical_basis(corners_by_ndof[n]),
                        "A0": _physical.reference_axes(group["X"], corners_by_ndof[n]),
                        "mu": mu,
                        "nu": nu,
                        "C": _physical.moduli_matrix(mu, nu),
                        "Cinv": _physical.moduli_matrix(mu, nu, inverse=True),
                        "S": np.zeros((len(cells), 12)),
                        "scale": np.ones(len(cells)),
                        "stored": np.zeros(len(cells)),
                    }
                )
            if mode == "material" and n == 8:
                # the hexahedra's material at their 8 Gauss points:
                # imppy/regncontrol/hourglass_material.py, attached to the
                # bundle's law once it exists (attach_material); B0 / V0
                # are the kernel's own one-point arrays. A rigid bullet's
                # hexahedra carry no constitutive state: they leave the
                # group
                if rigid_bullet:
                    keep = ~group["bullet"]
                    if not np.any(keep):
                        continue
                    for key in ("cells", "verts", "X", "bullet", "B0", "V0", "base"):
                        group[key] = group[key][keep]
                _physical = _physical_law()
                group.update(
                    {
                        "material": True,
                        "points": offsets[group["cells"]],
                        "h": _physical.classical_basis(corners_by_ndof[n]),
                        "A0": _physical.reference_axes(group["X"], corners_by_ndof[n]),
                        "runtime": None,
                        # reference gradients at the 2x2x2 Gauss points for
                        # the geometric point checks
                        "G8": gauss_point_gradients(group["X"], corners_by_ndof[n]),
                    }
                )
                _check_gauss_gradients(group["G8"], group["X"], corners_by_ndof[n], group["B0"])
            groups.append(group)
        runtime = cls(groups, len(coordinates), mode, kernels)
        runtime.rigid_bullet = bool(
            rigid_bullet
        )  # the step bound skips a rigid bullet's cells, like the material rows
        return runtime

    def _nodal(self, array: npt.ArrayLike) -> npt.NDArray[np.float64]:
        return np.asarray(array, dtype=float).reshape(3, self.n_vertices).T

    def force(
        self,
        displacement: npt.NDArray[np.float64],
        velocity: npt.NDArray[np.float64],
        activity: npt.NDArray[np.float64],
        statuses: Sequence[str] | None = None,
        *,
        dt: float | None = None,
        flow_stress: npt.NDArray[np.float64] | None = None,
        damage: npt.NDArray[np.float64] | None = None,
    ) -> tuple[npt.NDArray[np.float64], float, float]:
        """Return local force partials, viscous power [W] and bullet share.

        `statuses`, when given, are the parallel tags of the two nodal
        fields: both must be CUMULATED (or not parallel), since every local
        cell reads its shared vertices. Cells of activity zero (deleted)
        are skipped, not evaluated and multiplied by zero: a deleted cell's
        geometry may be degenerate.

        Physical groups (hexahedra under mode 'physical') advance their
        undamaged stress amplitudes over the CLOSED interval n-1 -> n: the
        call reads u_n and v_{n-1/2}, so `dt` is t_n - t_{n-1} (zero at the
        first step), and `flow_stress` and `damage` are point arrays at t_n
        (damage None when damage is off). The published force is s f with s
        = activity (1 - D). Diagnostics per call: the kernel work s times
        the undamaged work increment, the plastic dissipation, the stored
        energy a drop of s releases, (s_old - s) E_old with E_old the
        undamaged stored energy (a cell deleted since the last call
        releases s_old E_last), and the stored level; per cell kernel work
        = stored change + plastic + release. The call commits the history:
        call it once per accepted time level. Atomic library rollback
        restores it with the rest of the mechanical state; terminal CLI
        failures instead leave the solver unusable.
        """
        for tag in statuses or ():
            if tag not in ("CUMULATED", "NOT_PARALLEL"):
                raise RuntimeError(f"hourglass control reads a {tag} nodal field")
        U, V = self._nodal(displacement), self._nodal(velocity)
        out = np.zeros((self.n_vertices, 3))
        power = bullet = 0.0
        self.physical_local = np.zeros(2 * len(self.PHYSICAL_CHANNELS))
        if self.viscous_work_local is not None:
            self.viscous_work_local[:] = 0.0
        activity = np.asarray(activity, dtype=float)
        for g in self.groups:
            live = activity[g["cells"]] > 0.0
            if g["material"]:
                continue  # published by material_force, into the internal force (material work)
            if g["physical"]:
                self._physical_step(g, live, U, V, activity, out, dt, flow_stress, damage)
                continue
            native = (
                getattr(self.kernels, "hourglass_viscous_force", None)
                if self.mode == "viscous"
                else None
            )
            if callable(native):
                f, p = native(
                    g["verts"],
                    g["X"],
                    g["B0"],
                    g["V0"],
                    g["h"],
                    g["base"],
                    np.ascontiguousarray(activity[g["cells"]]),
                    np.ascontiguousarray(U.T.reshape(-1)),
                    np.ascontiguousarray(V.T.reshape(-1)),
                )
                np.add.at(out, g["verts"], f)
                power += float(p.sum())
                bullet += float(p[g["bullet"]].sum())
                continue
            viscous_work = self.viscous_work_local
            if viscous_work is not None:
                displacements = U[g["verts"]]
                forces = np.zeros_like(displacements)
            if np.any(live):
                verts = g["verts"][live]
                coefficient = g["base"][live] * activity[g["cells"][live]]
                f, p, _, _ = viscous_forces(
                    g["X"][live] + U[verts],
                    V[verts],
                    g["B0"][live],
                    g["V0"][live],
                    g["h"],
                    coefficient,
                )
                np.add.at(out, verts, f)
                power += float(p.sum())
                bullet += float(p[g["bullet"][live]].sum())
                if viscous_work is not None:
                    forces[live] = f
            if viscous_work is not None:
                previous = g.get("viscous_state")
                if previous is not None:
                    increment = -0.5 * np.einsum(
                        "enc,enc->e", previous[1] + forces, displacements - previous[0]
                    )
                    viscous_work[0] += increment.sum()
                    viscous_work[1] += increment[g["bullet"]].sum()
                # Only wedges in the active physical path retain endpoint
                # displacements and forces. Subtract U rather than X + U:
                # large reference translations must not erase small motion.
                # A removed cell's degenerate geometry is never evaluated.
                g["viscous_state"] = (displacements, forces)
        return out.T.ravel(), power, bullet

    def _geometry(
        self,
        g: "_Group",
        live: npt.NDArray[np.bool_],
        U: npt.NDArray[np.float64],
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], tuple[npt.NDArray[np.float64], ...]]:
        """Return (verts, x, geometry) of a physical group's live cells.

        The step bound (stiffness_rows, at select) and the force at the
        same level read the same positions: the second call reuses the
        first's evaluation (one polar, one K per cell per step) when the
        live set and the positions are unchanged.
        """
        _physical = _physical_law()
        verts = g["verts"][live]
        x = g["X"][live] + U[verts]
        cache = g.get("cache")
        if cache is not None and np.array_equal(cache[0], live) and np.array_equal(cache[1], x):
            return verts, x, cache[2]
        geometry = _physical.cell_geometry(
            x, g["B0"][live], g["V0"][live], g["h"], g["A0"][live], g["mu"][live], g["nu"][live]
        )
        g["cache"] = (live.copy(), x, geometry)
        return verts, x, geometry

    def _physical_step(
        self,
        g: "_Group",
        live: npt.NDArray[np.bool_],
        U: npt.NDArray[np.float64],
        V: npt.NDArray[np.float64],
        activity: npt.NDArray[np.float64],
        out: npt.NDArray[np.float64],
        dt: float | None,
        flow_stress: npt.ArrayLike | None,
        damage: npt.ArrayLike | None,
    ) -> None:
        if dt is None or flow_stress is None:
            raise ValueError("the physical hourglass law needs dt and the point flow stress")
        _physical = _physical_law()
        b_all = g["bullet"]
        # cells deleted since the last call: their published stored energy
        # leaves, released, with no work
        gone = (~live) & (g["scale"] > 0.0)
        if np.any(gone):
            release = g["scale"][gone] * g["stored"][gone]
            self.physical_local[4] += release.sum()
            self.physical_local[5] += release[b_all[gone]].sum()
            g["scale"][gone] = 0.0
            g["stored"][gone] = 0.0
        if not np.any(live):
            return
        verts, x, (_F, axes, gamma, Vol, b2, Bt, _K) = self._geometry(g, live, U)
        points = g["points"][live]
        sigma_y = np.asarray(flow_stress, dtype=float)[points]
        bad = np.isnan(sigma_y) | (sigma_y < 0.0)
        if np.any(bad):
            # fail closed: a NaN or negative flow stress must not pass the
            # plastic check as 'elastic'; +inf is admitted and means a body
            # the constitutive bundle forbids to flow (Taylor anvil, rigid
            # bullet)
            raise FloatingPointError(f"invalid flow stress in {int(np.sum(bad))} hourglass cells")
        s_new = activity[g["cells"][live]]
        if damage is not None:
            s_new = s_new * (1.0 - np.asarray(damage, dtype=float)[points])
        s_old = g["scale"][live]
        diagnostics: dict[str, Any] = {}
        S, f, stored, work, plastic = _physical.update(
            g["S"][live],
            x,
            V[verts],
            float(dt),
            g["B0"][live],
            g["V0"][live],
            g["h"],
            axes,
            g["mu"][live],
            g["nu"][live],
            sigma_y=sigma_y,
            geometry=(gamma, Vol, b2, Bt),
            moduli=(g["C"][live], g["Cinv"][live]),
            diagnostics=diagnostics,
        )
        stored_old = stored - work + plastic  # undamaged
        release = (s_old - s_new) * stored_old
        g["S"][live] = S
        g["scale"][live] = s_new
        g["stored"][live] = stored
        f = f * s_new[:, None, None]
        nv = self.n_vertices
        flat = verts.ravel()
        for c in range(3):
            out[:, c] += np.bincount(flat, weights=f[:, :, c].ravel(), minlength=nv)
        b = b_all[live]
        channels = (
            s_new * work,
            s_new * plastic,
            release,
            s_new * diagnostics["return_bias"],
            s_new * stored,
        )
        for i, value in enumerate(channels):
            self.physical_local[2 * i] += value.sum()
            self.physical_local[2 * i + 1] += value[b].sum()

    def stiffness_rows(
        self,
        displacement: npt.NDArray[np.float64],
        activity: npt.ArrayLike,
        statuses: Sequence[str] | None = None,
        damage: npt.ArrayLike | None = None,
        record: "PreparedKinematics | None" = None,
    ) -> npt.NDArray[np.float64]:
        """Return local rows (nv,) bounding the physical law's stiffness.

        Per cell, K_hg = B^T K B <= lambda_max(K) lambda_max(Gamma Gamma^T)
        I on the cell's nodes (imppy/regncontrol/hourglass_physical.py
        stiffness_bound), times activity (1 - D).

        An ELASTIC frozen-operator bound: the elastic K at the current
        geometry, without the geometric (initial-Q) stiffness; the radial
        return scales Q, it does not stiffen the elastic operator. The
        caller composes it with the material rows as a separate term:
        lambda(M^-1 (K_1pt + K_hg)) <= max_a k1_a/m_a + max_a kh_a/m_a.
        Cells of a rigid bullet are skipped, as the material rows skip
        them.
        """
        for tag in statuses or ():
            if tag not in ("CUMULATED", "NOT_PARALLEL"):
                raise RuntimeError(f"hourglass stiffness rows read a {tag} nodal field")
        U = self._nodal(displacement)
        rows = np.zeros(self.n_vertices)
        activity = np.asarray(activity, dtype=float)
        for g in self.groups:
            live = activity[g["cells"]] > 0.0
            if g["material"]:
                rows += self._material_rows(g, U, activity, record)
                continue
            if not g["physical"] or not np.any(live):
                continue
            verts, _, (_, _, gamma, _, _, _, K) = self._geometry(g, live, U)
            if self.rigid_bullet:
                gamma, K, verts = (
                    gamma[~g["bullet"][live]],
                    K[~g["bullet"][live]],
                    verts[~g["bullet"][live]],
                )
                live = live & ~g["bullet"]
                if not np.any(live):
                    continue
            s = activity[g["cells"][live]]
            if damage is not None:
                s = s * (1.0 - np.asarray(damage, dtype=float)[g["points"][live]])
            bound = _physical_law().stiffness_bound(gamma, K) * s
            rows += np.bincount(
                verts.ravel(), weights=np.repeat(bound, verts.shape[1]), minlength=self.n_vertices
            )
        return rows

    # -------------------------------- material hourglass (mode 'material')
    def material_group(self) -> "_Group | None":
        """Return this rank's material-hourglass group, or None."""
        for g in self.groups:
            if g["material"] and len(g["cells"]):
                return g
        return None

    def _material_runtime(self) -> "tuple[_Group, MaterialHourglass] | None":
        g = self.material_group()
        if g is None or g["runtime"] is None:
            return None
        return g, g["runtime"]

    def material_point_minima(
        self, material: "ConstitutiveRuntime", exist: npt.ArrayLike
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return (lanes, J8, S8), per-cell minima over the 2x2x2 points.

        The smallest singular value is the square root of the smallest
        eigenvalue of F^T F in closed form (smallest_singular_values: no
        iteration, no LinAlgError). Nonfinite existing-cell geometry raises
        FloatingPointError rather than fabricating a deletion criterion.
        The runtime carries the failure through its metric-MIN agreement
        and every rank refuses the step; serial callers receive the
        exception directly.
        """
        g = self.material_group()
        if g is None:
            return np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0)
        lanes = g["points"]
        J8, S8 = np.full(len(lanes), np.inf), np.full(len(lanes), np.inf)
        live = np.flatnonzero(np.asarray(exist, dtype=bool)[lanes])
        if not len(live):
            return lanes, J8, S8
        U = self._nodal(as_array_of(material.displacement))
        x = g["X"][live] + U[g["verts"][live]]
        with np.errstate(all="ignore"):
            F = np.einsum("eaj,epak->epjk", x, g["G8"][live]).reshape(-1, 3, 3)  # (8 m, 3, 3)
            J = _det3(F).reshape(len(live), 8)
            S = smallest_singular_values(F).reshape(len(live), 8)
        bad = ~(np.all(np.isfinite(J), axis=1) & np.all(np.isfinite(S), axis=1))
        if np.any(bad):
            raise FloatingPointError(
                "material hourglass point geometry: non-finite det F / stretch at the "
                "Gauss points of "
                f"cells {g['cells'][live[bad]].tolist()[:20]}"
            )
        J8[live], S8[live] = J.min(axis=1), S.min(axis=1)
        return lanes, J8, S8

    def attach_material(
        self,
        *,
        law: "J2Material",
        damage: "DamageSetup",
        weights: npt.ArrayLike,
        min_failed_points: str | int,
    ) -> "MaterialHourglass | None":
        """Build the material-hourglass runtime of the hexahedra."""
        from imppy.constitutive.damage import element_failure_thresholds
        from imppy.constitutive.material import J2Material
        from imppy.fem import material_hourglass_points as _sp
        from imppy.regncontrol import hourglass_material as _hm

        g = self.material_group()
        if g is None:
            return None
        pts = g["points"]
        sub = J2Material(
            law.kernels,
            np.asarray(law.mu)[pts],
            np.asarray(law.kappa)[pts],
            _sp.select_parameters(law.strength, pts),
            law.j_comp_min,
            law.j_min,
        )
        dmg: _hm.GroupDamage | None = None
        counts = None
        if damage is not None and damage.params is not None:
            lanes8 = np.repeat(pts, _sp.POINTS)
            dmg = dict(
                params=_hm._select_damage(damage.params, lanes8),
                blocks=None,
                weights=np.repeat(np.asarray(weights, dtype=float)[pts] / _sp.POINTS, _sp.POINTS),
                lanes=np.asarray(damage.lanes)[lanes8],
            )
            counts = np.array(
                element_failure_thresholds(
                    min_failed_points,
                    np.full(len(pts), _sp.POINTS, dtype=np.int64),
                    eligible=np.asarray(damage.lanes)[pts],
                )
            )
        runtime = _hm.MaterialHourglass(
            law=sub,
            X=g["X"],
            B0=g["B0"],
            V0=g["V0"],
            h=g["h"],
            A0=g["A0"],
            damage=dmg,
            failure_counts=counts,
        )
        g["runtime"] = runtime
        return runtime

    def _material_inputs(
        self, material: "ConstitutiveRuntime", g: "_Group"
    ) -> tuple[npt.NDArray[np.float64], ...]:
        U = self._nodal(as_array_of(material.displacement))
        V = self._nodal(as_array_of(material.velocity))
        return g["X"] + U[g["verts"]], V[g["verts"]]

    def before_return(
        self,
        material: "ConstitutiveRuntime",
        *,
        s_trial: npt.NDArray[np.float64],
        seq: npt.NDArray[np.float64],
        allow: npt.NDArray[np.bool_],
        dt: float,
    ) -> "_MaterialHook | None":
        """Run HOOK 1 BEFORE the bundle's return: kinematics and promotion.

        A failure becomes the step's first evidence (the agreed abort).
        Returns the hook state for after_return.
        """
        runtime = self._material_runtime()
        if runtime is None:
            return None
        g, mh = runtime
        gp = material.gp
        pts = g["points"]
        n = len(pts)
        active = gp.active_mask(material.cfg, material.cells)[pts]
        staged = (
            np.zeros(n, dtype=bool)
            if material.trial.excluded[0] is None
            else np.asarray(material.trial.excluded[0])[pts]
        )
        F = material.kinematics.F[0]
        F = np.broadcast_to(np.eye(3), (n, 3, 3)).copy() if F is None else np.asarray(F)[pts]
        R = material.kinematics.polar[0]
        R = np.broadcast_to(np.eye(3), (n, 3, 3)).copy() if R is None else np.asarray(R)[pts]
        allow_bundle = np.asarray(allow)[pts].copy()
        try:
            x, v = self._material_inputs(material, g)
            mh.prepare(x=x, v=v, F=F, R=R, dt=dt, live=active & ~staged)
            promote, err = mh.promotion(
                s_trial_centroid=np.asarray(s_trial)[:, pts].T,
                allow=allow_bundle,
                active=active,
                skip=staged,
                seq_centroid=np.asarray(seq)[pts],
            )
        except Exception as e:  # the first-evidence path, never a per-rank traceback
            promote, err = (
                np.zeros(n, dtype=bool),
                f"material hourglass kinematics: {type(e).__name__}: {e}",
            )
        hook: _MaterialHook = dict(
            promote=promote,
            allow=allow_bundle,
            active=active,
            staged=staged,
            s_old=np.stack(
                [
                    as_array_of(getattr(material.history, c))[pts]
                    for c in ("s11", "s22", "s33", "s12", "s23", "s13")
                ],
                axis=1,
            ),
            failed=err,
        )
        lanes = pts[mh.state["promoted"] | promote]
        if err is not None:
            if material.trial.nonfinite[0] is None:
                material.trial.nonfinite[0] = err
            lanes = pts[
                mh.state["promoted"]
            ]  # the step aborts; the promoted centroids still never flow
        s_trial[:, lanes] = 0.0
        seq[lanes] = 0.0
        allow[lanes] = False
        return hook

    def after_return(
        self,
        material: "ConstitutiveRuntime",
        hook: "_MaterialHook",
        *,
        Ddev: npt.ArrayLike,
        mask_pl: npt.ArrayLike,
        dt: float,
        use_rate: bool,
    ) -> tuple[
        tuple[float, ...],
        int,
        float,
        float,
        tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]] | None,
    ]:
        """Run HOOK 2 after the bundle's return (material-hourglass step).

        Returns the rank's body-split plastic work [J], flowing point
        count, maximum plastic increment, internal channel [J], and an
        optional sparse per-cell work receipt (centroid point indices,
        plastic work [J]) for output.plastic_cells. A failure becomes the
        first evidence.
        """
        runtime = self._material_runtime()
        if runtime is None:
            raise RuntimeError("material hourglass group lost between return stages")
        g, mh = runtime
        gp = material.gp
        pts = g["points"]
        n = len(pts)
        zero = ((0.0, 0.0), 0, 0.0, 0.0, None)
        if hook["failed"] is not None:
            return zero
        dormant = ~mh.state["promoted"] & ~hook["promote"]
        if np.any(np.asarray(mask_pl)[pts][dormant]):
            if material.trial.nonfinite[0] is None:
                material.trial.nonfinite[0] = (
                    "material hourglass invariant violated: a dormant hexahedron's "
                    "centroid flowed on "
                    f"{int(np.count_nonzero(np.asarray(mask_pl)[pts][dormant]))} cell(s)"
                )
            return zero
        J = material.kinematics.J[0]
        J = np.ones(n) if J is None else np.asarray(J)[pts]
        dR = material.kinematics.rotation[0]
        dR = np.broadcast_to(np.eye(3), (n, 3, 3)).copy() if dR is None else np.asarray(dR)[pts]
        p_cell = as_array_of(material.history.p)[pts]
        info, err = mh.step(
            promote=hook["promote"],
            s_centroid_old=hook["s_old"],
            Ddev=np.asarray(Ddev)[pts],
            dR=dR,
            p_cell=p_cell,
            K=np.asarray(gp.kappa)[pts],
            use_rate=use_rate,
            allow=hook["allow"],
            active=hook["active"],
            J=J,
            activity=gp.active_weights(material.cfg, material.cells)[pts],
            skip=hook["staged"],
        )
        if err is not None:
            if material.trial.nonfinite[0] is None:
                material.trial.nonfinite[0] = err
            return zero
        if info is None:
            raise RuntimeError("material hourglass returned neither a result nor an error")
        out = info["out"]
        n_plastic = 0
        max_dep = 0.0
        if out is not None:
            max_dep = float(np.max(out["ret"].dep, initial=0.0))
            i = info["cells"]
            seq = as_array_of(material.history.seq)
            seq[pts[i]] = np.asarray(out["ret"].seq).reshape(len(i), 8).max(axis=1)
            n_plastic = int(np.count_nonzero(out["ret"].mask_pl))
            bound = (
                np.asarray(gp.kappa)[pts[i]]
                * np.log(material.cfg.limits.j_comp_min)
                / material.cfg.limits.j_comp_min
            )
            past = int(np.count_nonzero(out["p_point"] < bound[:, None]))
            if past:
                material.energy_transfers.pclamp_events += past
                material.energy_transfers.pclamp_steps += 1
        bullet = np.asarray(gp.mat_idx)[pts] == 1
        pl = info["plastic"]
        # These energies already exist for the scalar/body work sums. Keep
        # the cell association only when the existing cell-output consumer
        # needs it.
        receipt = (pts, pl) if material.cfg.output.plastic_cells else None
        return (
            (float(pl[~bullet].sum()), float(pl[bullet].sum())),
            n_plastic,
            max_dep,
            float(info["internal"].sum()),
            receipt,
        )

    def material_force(
        self,
        displacement: npt.NDArray[np.float64],
        activity: npt.ArrayLike,
        record: "PreparedKinematics",
        p_gp: npt.ArrayLike,
        *,
        record_points: npt.NDArray[np.int64] | None = None,
    ) -> npt.NDArray[np.float64]:
        """Return the material-hourglass LOCAL internal-force partials.

        For removal work, record_points maps compact record rows to global
        point indices; missing group rows keep identity geometry.
        """
        nv = self.n_vertices
        runtime = self._material_runtime()
        if runtime is None:
            return np.zeros(3 * nv)
        g, mh = runtime
        pts = g["points"]
        U = self._nodal(displacement)
        a = np.asarray(activity, dtype=float)[g["cells"]]
        if record_points is None:
            f = mh.force(
                x=g["X"] + U[g["verts"]],
                F=np.asarray(record.F)[pts],
                cofactor=np.asarray(record.cofactor)[pts],
                determinant=np.asarray(record.determinant)[pts],
                p_cell=np.asarray(p_gp)[pts],
                activity=a,
            )
        else:
            F, cof, J = _material_point_kinematics(record, pts, record_points, a > 0.0)
            f = mh.force(
                x=g["X"] + U[g["verts"]],
                F=F,
                cofactor=cof,
                determinant=J,
                p_cell=np.asarray(p_gp)[pts],
                activity=a,
            )
            del F, cof, J
        out = np.zeros((nv, 3))
        flat = g["verts"].ravel()
        for c in range(3):
            out[:, c] = np.bincount(flat, weights=f[:, :, c].ravel(), minlength=nv)
        return out.T.ravel()

    def _material_rows(
        self,
        g: "_Group",
        U: npt.NDArray[np.float64],
        activity: npt.ArrayLike,
        record: "PreparedKinematics | None",
    ) -> npt.NDArray[np.float64]:
        mh = g["runtime"]
        if mh is None or record is None or not len(g["cells"]):
            return np.zeros(self.n_vertices)
        pts = g["points"]
        a = np.asarray(activity, dtype=float)[g["cells"]]
        if self.rigid_bullet:
            a = np.where(g["bullet"], 0.0, a)
        F = np.asarray(record.F)[pts]
        det = np.asarray(record.determinant)[pts]
        bound = (
            mh.rows(x=g["X"] + U[g["verts"]], F=F, K_eff=mh.kappa, determinant=det, activity=a) * a
        )
        rows = np.asarray(
            np.bincount(g["verts"].ravel(), weights=np.repeat(bound, 8), minlength=self.n_vertices),
            dtype=float,
        )
        # the geometric part the bundle's element rows do not see (pressure
        # fluctuation; a dormant cell's field), in their own row form w a M
        # |b_k| sum_l |b_l|
        live = a > 0.0
        if np.any(live):
            M = mh.geometric_modulus(determinant=np.where(live, det, 1.0), activity=a)
            bn = mh.current_gradient_norms(np.where(live[:, None, None], F, np.eye(3)))
            contrib = (g["V0"] * a * M)[:, None] * bn * bn.sum(axis=1)[:, None]
            rows += np.bincount(
                g["verts"].ravel(),
                weights=np.where(live[:, None], contrib, 0.0).ravel(),
                minlength=self.n_vertices,
            )
        return rows

    def material_stored(
        self,
        material: "ConstitutiveRuntime",
        cell_weight: npt.ArrayLike,
        *,
        state: dict[str, Any] | None = None,
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64]]:
        """Return the promoted GP mask and material-hourglass energy [J].

        The caller zeroes the promoted centroids' own pressure term (the
        material-hourglass per-point form replaces it).
        """
        runtime = self._material_runtime()
        if runtime is None:
            return np.zeros(material.gp.n_gp, dtype=bool), np.zeros(0)
        g, mh = runtime
        pts = g["points"]
        st = mh.state if state is None else state
        J = material.kinematics.J[0]
        J = np.ones(len(pts)) if J is None else np.asarray(J)[pts]
        e = mh.stored(
            p_cell=as_array_of(material.history.p)[pts],
            J=J,
            activity=np.asarray(cell_weight, dtype=float)[g["cells"]],
            state=st,
        )
        promoted = np.zeros(material.gp.n_gp, dtype=bool)
        promoted[pts[st["promoted"]]] = True
        return promoted, e

    def material_commit_terms(
        self, material: "ConstitutiveRuntime", *, deletion: bool
    ) -> tuple[npt.NDArray[np.int64], float, float]:
        """Return the material-hourglass terms of the rank-local trial.

        Neutral without a runtime.
        """
        runtime = self._material_runtime()
        if runtime is None or runtime[1].trial is None:
            return np.zeros(0, dtype=np.int64), 0.0, 0.0
        g, mh = runtime
        pts = g["points"]
        J = material.kinematics.J[0]
        J = np.ones(len(pts)) if J is None else np.asarray(J)[pts]
        a = material.gp.active_weights(material.cfg, material.cells)[pts]
        staged = (
            None
            if material.trial.excluded[0] is None
            else np.asarray(material.trial.excluded[0])[pts]
        )
        dE, trunc = mh.damage_release(
            p_cell=as_array_of(material.history.p)[pts], J=J, activity=a, staged=staged
        )
        failed = (
            g["cells"][mh.failed_cells(state=mh.trial) & (a > 0.0)]
            if deletion
            else np.zeros(0, dtype=np.int64)
        )
        return failed, dE, trunc

    def material_damage_counts(self) -> tuple[int, ...]:
        runtime = self._material_runtime()
        return (0, 0, 0) if runtime is None else runtime[1].damage_counts()

    # ----------------------------  the observation readers of the 8 points
    def _existing(self, material: "ConstitutiveRuntime", g: "_Group") -> npt.NDArray[np.bool_]:
        """Return the existing-elements mask at the group's points."""
        existing = np.asarray(material.gp.active_mask(material.cfg, material.cells))
        return existing[g["points"]]

    def material_field_maxima(self, material: "ConstitutiveRuntime") -> tuple[float, ...]:
        """Return (vm_max, eqp_max) of promoted existing cells (local)."""
        runtime = self._material_runtime()
        if runtime is None:
            return (0.0, 0.0)
        g, mh = runtime
        return mh.field_maxima(self._existing(material, g))

    def material_eqp_crossing(
        self, material: "ConstitutiveRuntime", calibration_gp: npt.ArrayLike
    ) -> bool:
        """Check promoted existing points against the calibration limit."""
        runtime = self._material_runtime()
        if runtime is None:
            return False
        g, mh = runtime
        # the step's trial when there is one: the verdict reads it after
        # the return, before the commit (the bundle's history.eqp holds the
        # step's values then); the committed state otherwise
        return mh.eqp_crossing(
            self._existing(material, g),
            np.asarray(calibration_gp, dtype=float)[g["points"]],
            state=mh.trial if mh.trial is not None else mh.state,
        )

    def material_observe_eqp(self, values: npt.NDArray[np.float64]) -> None:
        """Write each promoted cell's 8-point mean eqp into `values`."""
        runtime = self._material_runtime()
        if runtime is None:
            return
        g, mh = runtime
        cells, means = mh.cell_mean_eqp()
        if len(cells):
            values[g["points"][cells]] = means

    def material_evidence(self, material: "ConstitutiveRuntime") -> tuple[int, int, int, int]:
        """Return rank-local promoted-cell counts and Newton iterations."""
        runtime = self._material_runtime()
        if runtime is None:
            return (0, 0, 0, 0)
        g, mh = runtime
        return mh.evidence(self._existing(material, g))

    def commit_material(self) -> None:
        """Accept the material-hourglass trial at constitutive commit."""
        g = self.material_group()
        if g is not None and g["runtime"] is not None:
            g["runtime"].commit()

    def damping_rows(
        self, displacement: npt.NDArray[np.float64], activity: npt.ArrayLike
    ) -> npt.NDArray[np.float64]:
        """Return local nodal rows (nv,) of the hourglass damping bound."""
        U = self._nodal(displacement)
        rows = np.zeros(self.n_vertices)
        activity = np.asarray(activity, dtype=float)
        for g in self.groups:
            live = activity[g["cells"]] > 0.0
            if g["physical"] or g["material"] or not np.any(live):
                continue  # the physical law is a stiffness: the element step bound covers it
            native = (
                getattr(self.kernels, "hourglass_viscous_rows", None)
                if self.mode == "viscous"
                else None
            )
            if callable(native):
                bounds = native(
                    g["verts"],
                    g["X"],
                    g["B0"],
                    g["V0"],
                    g["h"],
                    g["base"],
                    np.ascontiguousarray(activity[g["cells"]]),
                    np.ascontiguousarray(U.T.reshape(-1)),
                )
                np.add.at(rows, g["verts"], bounds)
                continue
            verts = g["verts"][live]
            gamma, J = projected_vectors(g["X"][live] + U[verts], g["B0"][live], g["h"])
            a_h = (
                g["base"][live]
                * activity[g["cells"][live]]
                * np.cbrt(np.abs(J) * g["V0"][live]) ** 2
                / np.abs(J)
            )
            # SUM, not max, over the cells sharing a node: sum_e
            # lambda_max(C_e) I_e bounds the assembled damping matrix's
            # diagonal block (on a uniform mesh an interior node holds 8
            # cells' eigenvalues)
            np.add.at(rows, verts, damping_row_bound(a_h, gamma))
        return rows
