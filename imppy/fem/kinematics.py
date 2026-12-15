"""Rank-local Gauss-point kinematics from cached physical shape gradients.

With component-major nodal storage: F = I + Grad_X(u), L = Grad_X(v) F^-1,
D = sym(L). The inverse transpose uses s(J) Cof(F) / max(abs(J),
j_inv_min), where s(J) is +1 for J >= 0 and -1 otherwise. Below the
determinant floor it differs from the true inverse; the floor does not
validate the cell. Trial stress and von Mises stress follow the configured
objective rate.

Pure array references use the contraction order in
imppy/constitutive/cpp/kinematics.hpp. IMPPY maps Basix basis gradients
through imppy/fem/operators.py and selects quadrature in
imppy/fem/quadrature.py. These cached gradients are with respect to the
reference physical coordinates.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

# Every contraction below is spelled out in a FIXED ORDER -- the vertex
# loop of the gradients, the three-term matrix products, the nine-term
# Frobenius sums -- so the native implementation
# (imppy/constitutive/cpp/kinematics.hpp) reproduces it bit for bit;
# np.einsum's reduction order is an implementation detail.
_I3 = np.eye(3)


def rotation_increment(
    r_new: npt.ArrayLike, r_old: npt.ArrayLike, out: npt.NDArray[np.float64] | None = None
) -> npt.NDArray[np.float64]:
    """GN increment R_new R_old^T; keep the original einsum as the oracle.

    Inputs are canonical C-order float64 stacks. Optional storage is
    private to the increment, never either rotation history (including
    overlapping views). Reusing it does not commit R_old. Empty rank-local
    stacks are valid.
    """
    a, b = np.asarray(r_new, dtype=float), np.asarray(r_old, dtype=float)
    if a.ndim != 3 or a.shape[1:] != (3, 3) or b.shape != a.shape:
        raise ValueError("rotation_increment: expected matching (n, 3, 3) stacks")
    if out is not None:
        if (
            not isinstance(out, np.ndarray)
            or out.dtype != np.float64
            or out.shape != a.shape
            or not out.flags.c_contiguous
            or not out.flags.writeable
        ):
            raise ValueError(
                "rotation_increment: out must be writable C-order float64 with matching shape"
            )
        if (
            np.shares_memory(out, a)
            or np.shares_memory(out, b)
            or any(
                np.shares_memory(out, src)
                for src in (r_new, r_old)
                if isinstance(src, np.ndarray) and src.dtype != np.float64
            )
        ):
            raise ValueError("rotation_increment: out must not overlap inputs")
    return np.einsum("nij,nkj->nik", np.ascontiguousarray(a), np.ascontiguousarray(b), out=out)


def _mm(A: npt.NDArray[np.float64], B: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return A @ B for (n,3,3) stacks in a fixed summation order."""
    return (A[:, :, 0:1] * B[:, 0:1, :] + A[:, :, 1:2] * B[:, 1:2, :]) + A[:, :, 2:3] * B[:, 2:3, :]


def _frob2(A: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Sum the squares of the nine entries, row-major, sequentially."""
    a = A.reshape(A.shape[0], 9)
    s = a[:, 0] * a[:, 0]
    for k in range(1, 9):
        s = s + a[:, k] * a[:, k]
    return s


def _trace(A: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return (A[:, 0, 0] + A[:, 1, 1]) + A[:, 2, 2]


def det3_closed(M: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the closed-form determinant in determinant3's order."""
    return (
        M[:, 0, 0] * (M[:, 1, 1] * M[:, 2, 2] - M[:, 1, 2] * M[:, 2, 1])
        - M[:, 0, 1] * (M[:, 1, 0] * M[:, 2, 2] - M[:, 1, 2] * M[:, 2, 0])
        + M[:, 0, 2] * (M[:, 1, 0] * M[:, 2, 1] - M[:, 1, 1] * M[:, 2, 0])
    )


def gp_gradients(
    a: npt.NDArray[np.float64],
    nv: int,
    elverts: npt.ArrayLike,
    gp2el: npt.ArrayLike,
    gradN: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Reference-coordinate gradient of a component-major nodal field.

    Input a has shape (3*nv,): x values, then y, then z. The result has
    shape (points,3,3), with G[q,i,J] = sum_k a_i(vertex k) dN_k/dX_J(q).
    The derivative is with respect to reference position X, including when
    a stores velocity. Padded vertex slots have zero gradients.
    Connectivity must have integer dtype; floats and Boolean masks are not
    vertex IDs.
    """
    elverts, gp2el = np.asarray(elverts), np.asarray(gp2el)
    _validate_gradient_indices(nv, elverts, gp2el)
    return _gp_gradients(a, nv, elverts, gp2el, gradN)


def _validate_gradient_indices(nv: int, elverts: npt.NDArray[Any], gp2el: npt.NDArray[Any]) -> None:
    """Validate complete connectivity before gathering point support."""
    for name, indices, upper in (("elverts", elverts, nv), ("gp2el", gp2el, len(elverts))):
        if indices.dtype.kind not in "iu":
            raise IndexError(f"{name}: expected an integer index array")
        if np.any(indices < 0) or np.any(indices >= upper):
            raise ValueError(f"{name}: index out of range")


def _point_gradients(
    a: npt.NDArray[np.float64],
    nv: int,
    vertices: npt.NDArray[np.integer[Any]],
    gradN: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Contract a canonical nodal vector in order, one vertex at a time.

    The nodal table is a view. Only (points,3) values are gathered for a
    vertex; no (points,maxn,3) value table is retained. The complete point
    support may be shared by displacement and velocity within one
    preparation call.
    """
    A = a.reshape(3, int(nv)).T
    G = A[vertices[:, 0], :, None] * gradN[:, 0, None, :]
    for v in range(1, gradN.shape[1]):
        G = G + A[vertices[:, v], :, None] * gradN[:, v, None, :]
    return G


def _gp_gradients(
    a: npt.NDArray[np.float64],
    nv: int,
    elverts: npt.NDArray[np.integer[Any]],
    gp2el: npt.NDArray[np.integer[Any]],
    gradN: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Return the ordered contraction; the caller admitted connectivity."""
    if (
        type(a) is np.ndarray
        and a.dtype == np.float64
        and isinstance(nv, (int, np.integer))
        and a.shape == (3 * int(nv),)
        and isinstance(elverts, np.ndarray)
        and elverts.ndim == 2
        and isinstance(gp2el, np.ndarray)
        and gp2el.ndim == 1
        and isinstance(gradN, np.ndarray)
        and gradN.ndim == 3
    ):
        return _point_gradients(a, nv, elverts[gp2el], gradN)
    # Keep the existing coercion and failure behavior for other direct
    # callers.
    A = np.stack([a[:nv], a[nv : 2 * nv], a[2 * nv : 3 * nv]], axis=1)  # (nv, 3)
    Ae = A[elverts[gp2el]]  # (n_gp, maxn, 3)
    G: npt.NDArray[np.float64] = Ae[:, 0, :, None] * gradN[:, 0, None, :]
    for v in range(1, gradN.shape[1]):
        G = G + Ae[:, v, :, None] * gradN[:, v, None, :]
    return G


def cofactor3(M: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Closed-form cofactor matrices for the 3x3 matrices in M."""
    C = np.empty_like(M)
    # Row/column indices left after deleting index 0, 1 or 2.
    minors = ((1, 2), (0, 2), (0, 1))
    for i, (r0, r1) in enumerate(minors):
        for j, (c0, c1) in enumerate(minors):
            C[:, i, j] = (-1) ** (i + j) * (
                M[:, r0, c0] * M[:, r1, c1] - M[:, r0, c1] * M[:, r1, c0]
            )
    return C


def deformation(
    grad_u: npt.NDArray[np.float64], j_inv_min: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return F = I + grad u, its determinant and the regularized inverse.

    With reference gradients, FinvT = s(J) Cof(F) / max(|J|, j_inv_min)
    and Finv = FinvT^T; s(J) is +1 at J >= 0 and -1 otherwise.
    """
    F, J, inverse, _ = _deformation(grad_u, j_inv_min)
    return F, J, inverse


def _deformation(
    grad_u: npt.NDArray[np.float64], j_inv_min: float
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    F = grad_u + _I3
    J = det3_closed(F)
    Jreg = np.maximum(np.abs(J), j_inv_min)
    C = cofactor3(F)
    FinvT = np.where(J >= 0.0, 1.0, -1.0)[:, None, None] * C / Jreg[:, None, None]
    return F, J, FinvT.transpose(0, 2, 1), C


def spatial_rates(
    grad_v: npt.NDArray[np.float64], Finv: npt.NDArray[np.float64]
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """L = grad v F^-1, D = sym L, trD, D_dev."""
    L = _mm(grad_v, Finv)
    D = 0.5 * (L + L.transpose(0, 2, 1))
    trD = _trace(D)
    D_dev = D - (trD / 3.0)[:, None, None] * _I3
    return L, D, trD, D_dev


def sym_from_components(
    s11: npt.NDArray[np.float64],
    s22: npt.NDArray[np.float64],
    s33: npt.NDArray[np.float64],
    s12: npt.NDArray[np.float64],
    s23: npt.NDArray[np.float64],
    s13: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    S = np.empty((s11.shape[0], 3, 3))
    S[:, 0, 0] = s11
    S[:, 1, 1] = s22
    S[:, 2, 2] = s33
    S[:, 0, 1] = S[:, 1, 0] = s12
    S[:, 1, 2] = S[:, 2, 1] = s23
    S[:, 0, 2] = S[:, 2, 0] = s13
    return S


def trial_gn(
    dR: npt.NDArray[np.float64],
    S_old: npt.NDArray[np.float64],
    D_dev: npt.NDArray[np.float64],
    mu: npt.NDArray[np.float64],
    dt: float,
) -> npt.NDArray[np.float64]:
    """Return Green-Naghdi s_trial = dR s_old dR^T + dt 2 mu D_dev."""
    S = _mm(_mm(dR, S_old), dR.transpose(0, 2, 1)) + (dt * (2.0 * mu))[:, None, None] * D_dev
    return 0.5 * (S + S.transpose(0, 2, 1))


SPIN_SERIES_BELOW = 1e-4  # |dt W| below which Rodrigues' coefficients use their series


def spin_increment(W: npt.NDArray[np.float64], dt: float) -> npt.NDArray[np.float64]:
    """Return R = exp(dt W) for skew W, by Rodrigues.

    R = I + a K + b K^2, K = dt W, phi = |axial(K)|, a = sin(phi)/phi,
    b = (1 - cos(phi))/phi^2.

    Below SPIN_SERIES_BELOW the two-term series (a = 1 - phi^2/6,
    b = 1/2 - phi^2/24) is used: its truncation is O(phi^4) < 1e-17 there
    and it avoids the 0/0. Exactly orthogonal to roundoff for any spin,
    where the first-order I + K is not.
    """
    K = dt * W
    w0, w1, w2 = K[:, 2, 1], K[:, 0, 2], K[:, 1, 0]
    phi2 = w0 * w0 + w1 * w1 + w2 * w2
    phi = np.sqrt(phi2)
    small = phi < SPIN_SERIES_BELOW
    safe = np.where(small, 1.0, phi)
    a = np.where(small, 1.0 - phi2 / 6.0, np.sin(safe) / safe)
    b = np.where(small, 0.5 - phi2 / 24.0, (1.0 - np.cos(safe)) / (safe * safe))
    return (_I3 + a[:, None, None] * K) + b[:, None, None] * _mm(K, K)


def trial_jaumann(
    L: npt.NDArray[np.float64],
    S_old: npt.NDArray[np.float64],
    D_dev: npt.NDArray[np.float64],
    mu: npt.NDArray[np.float64],
    dt: float,
) -> npt.NDArray[np.float64]:
    """Return the Jaumann trial stress, integrated exactly in the spin.

    The exponential spin update preserves the stress norm under a rigid
    rotation.
    """
    W = 0.5 * (L - L.transpose(0, 2, 1))
    return trial_gn(spin_increment(W, dt), S_old, D_dev, mu, dt)


def deviatoric(S: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Project each Cauchy-stress tensor onto its traceless deviator."""
    return S - (_trace(S) / 3.0)[:, None, None] * _I3


def von_mises(S: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return sqrt(1.5 S:S), retaining finite invariants on range loss."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        square = 1.5 * _frob2(S)
        result = np.sqrt(square)
    recover = (square < np.finfo(float).tiny) | ~np.isfinite(square)
    if np.any(recover):
        # Ordinary positive squared sums already establish finite input and
        # sufficient range. Inspect/scale only exceptional rows, retaining
        # invalid values and distinguishing true zero from square
        # underflow.
        rows = np.flatnonzero(recover)
        tensor = S[rows]
        largest = np.max(np.abs(tensor), axis=(1, 2))
        finite = np.all(np.isfinite(tensor), axis=(1, 2)) & (largest > 0.0)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            normalized = tensor[finite] / largest[finite, None, None]
            result[rows[finite]] = largest[finite] * np.sqrt(1.5 * _frob2(normalized))
    return result


def gp_deformation(
    a: npt.NDArray[np.float64],
    nv: int,
    elverts: npt.ArrayLike,
    gp2el: npt.ArrayLike,
    gradN: npt.NDArray[np.float64],
    j_inv_min: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Map nodal displacement to F/inverse; kept as the unfused oracle."""
    F, _, inverse = deformation(gp_gradients(a, nv, elverts, gp2el, gradN), j_inv_min)
    return F, inverse


def gp_rates(
    a: npt.NDArray[np.float64],
    nv: int,
    elverts: npt.ArrayLike,
    gp2el: npt.ArrayLike,
    gradN: npt.NDArray[np.float64],
    inverse: npt.NDArray[np.float64],
    *,
    need_velocity_gradient: bool,
) -> tuple[npt.NDArray[np.float64] | None, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Nodal velocity to required rates; GN does not retain L or D."""
    L, _, trace, deviator = spatial_rates(gp_gradients(a, nv, elverts, gp2el, gradN), inverse)
    return L if need_velocity_gradient else None, trace, deviator


def gp_prepared(
    u: npt.ArrayLike,
    v: npt.ArrayLike,
    nv: int,
    elverts: npt.ArrayLike,
    gp2el: npt.ArrayLike,
    gradN: npt.ArrayLike,
    offsets: npt.ArrayLike,
    j_inv_min: float,
    *,
    need_velocity_gradient: bool,
    need_force_diagonal: bool = True,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64] | None,
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64] | None,
]:
    """Return shared raw kinematics; each rate path keeps its arithmetic.

    Force diagonal rates retain its strict-positive determinant sign and
    reciprocal inverse. No activity, B-bar, rate cap or sanitation is
    applied. Outputs: F, inverse, optional L, trD, Ddev, cofactor, closed
    J, optional force diag(D). The distinct force rates are needed only by
    bulk viscosity; direct callers retain the eager output unless they
    explicitly omit it.
    """
    u, v, gradN = (np.asarray(a, dtype=float) for a in (u, v, gradN))
    elverts, gp2el, offsets = (np.asarray(a) for a in (elverts, gp2el, offsets))
    if (
        nv < 0
        or u.shape != (3 * nv,)
        or v.shape != u.shape
        or elverts.ndim != 2
        or elverts.shape[1] < 1
        or gradN.ndim != 3
        or gradN.shape[1:] != (elverts.shape[1], 3)
        or gp2el.shape != (len(gradN),)
    ):
        raise ValueError("gp_prepared: incompatible nodal/gradient shapes")
    if offsets.dtype.kind not in "iu":
        raise IndexError("offsets: expected an integer index array")
    if (
        offsets.shape != (len(elverts) + 1,)
        or offsets[0] != 0
        or offsets[-1] != len(gradN)
        or np.any(offsets[1:] < offsets[:-1])
        or np.any(offsets > len(gradN))
    ):
        raise ValueError("gp_prepared: invalid element offsets")
    expected = np.repeat(np.arange(len(elverts)), np.diff(offsets.astype(np.int64)))
    if not np.array_equal(gp2el, expected):
        raise ValueError("gp_prepared: points must be element-contiguous")
    if isinstance(nv, (int, np.integer)):
        _validate_gradient_indices(nv, elverts, gp2el)
        vertices = elverts[gp2el]
        Gu = _point_gradients(u, nv, vertices, gradN)
        Gv = _point_gradients(v, nv, vertices, gradN)
        del vertices
    else:
        Gu = gp_gradients(u, nv, elverts, gp2el, gradN)
        Gv = _gp_gradients(v, nv, elverts, gp2el, gradN)
    F, J, inverse, C = _deformation(Gu, j_inv_min)
    L, _, trace, dev = spatial_rates(Gv, inverse)
    force_diagonal = None
    if need_force_diagonal:
        absj = np.where(J > 0.0, J, -J)
        denom = np.where(absj - j_inv_min > 0.0, absj, j_inv_min)
        inverse_force = (
            (1.0 / denom)[:, None, None] * (np.where(J > 0.0, 1.0, -1.0)[:, None, None] * C)
        ).transpose(0, 2, 1)
        diagonal = (
            Gv[:, :, 0] * inverse_force[:, 0, :] + Gv[:, :, 1] * inverse_force[:, 1, :]
        ) + Gv[:, :, 2] * inverse_force[:, 2, :]
        # Retain the force symmetrization's add-then-scale overflow
        # behavior.
        np.add(diagonal, diagonal, out=diagonal)
        np.multiply(diagonal, 0.5, out=diagonal)
        force_diagonal = diagonal
    return F, inverse, L if need_velocity_gradient else None, trace, dev, C, J, force_diagonal


def trial_stress(
    stress: Sequence[npt.NDArray[np.float64]],
    Ddev: npt.ArrayLike,
    mu: npt.ArrayLike,
    dt: float,
    activity: npt.ArrayLike,
    *,
    rate: str,
    rotation: npt.NDArray[np.float64] | None = None,
    L: npt.NDArray[np.float64] | None = None,
    out: npt.NDArray[np.float64] | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return objective effective stress; activity is a mask, not a weight.

    The Python oracle deliberately composes the original array operations.
    The native implementation fuses only their storage/traversals, not
    their arithmetic. Output scratch must not alias any input or history
    field.
    """
    if rate not in ("gn", "jaumann"):
        raise ValueError("unknown objective stress rate")
    if len(stress) != 6:
        raise ValueError("trial_stress requires six stress components")
    # Conversion can copy a non-float64 view that still aliases output
    # storage. Preserve those original owners for the same
    # history-exclusion contract.
    originals = (*stress, Ddev, mu, activity) if out is not None else ()
    stress = tuple(np.asarray(c, dtype=float) for c in stress)
    Ddev, mu, activity = (np.asarray(a, dtype=float) for a in (Ddev, mu, activity))
    n = len(mu)
    if (
        mu.shape != (n,)
        or activity.shape != (n,)
        or Ddev.shape != (n, 3, 3)
        or any(c.shape != (n,) for c in stress)
    ):
        raise ValueError("trial_stress requires matching GP shapes")
    for name, value, shape in (("rotation", rotation, (n, 3, 3)), ("L", L, (n, 3, 3))):
        if value is not None and np.asarray(value).shape != shape:
            raise ValueError(f"trial_stress: invalid {name} shape")
    if rate != "gn" and L is None:
        raise ValueError("trial_stress: rate requires velocity-gradient inputs")
    inputs = (*stress, Ddev, mu, activity, rotation, L)
    if out is None:
        out = np.empty((6, n))
    elif (
        not isinstance(out, np.ndarray)
        or out.dtype != np.float64
        or out.shape != (6, n)
        or not out.flags.c_contiguous
        or not out.flags.writeable
    ):
        raise ValueError("trial_stress: out must be writable C-order float64 with shape (6,n)")
    elif any(np.shares_memory(out, a) for a in inputs if a is not None) or any(
        np.shares_memory(out, a)
        for a in originals
        if isinstance(a, np.ndarray) and a.dtype != np.float64
    ):
        raise ValueError("trial_stress: out must not overlap inputs")
    old = sym_from_components(*stress)
    if rate == "gn":
        R = np.broadcast_to(_I3, (n, 3, 3)) if rotation is None else rotation
        trial = trial_gn(R, old, Ddev, mu, dt)
    else:
        trial = trial_jaumann(L, old, Ddev, mu, dt)  # type: ignore[arg-type]
    trial = deviatoric(trial)
    exists = activity > 0.0
    equivalent = von_mises(trial) * exists
    for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))):
        out[k] = trial[:, i, j] * exists
    return out, equivalent
