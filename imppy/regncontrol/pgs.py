"""Projected Gauss-Seidel convergence gates shared by DC and KIN.

Stationarity, primal feasibility and complementarity are independent gates.
Multiplier and constraint tolerances arrive from SolversConfig;
DC and KIN have different physical units. Non-finite data never converge.
"""

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import partial
from itertools import islice
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    _Packed = tuple[
        npt.NDArray[np.int64],
        npt.NDArray[np.int64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]
    _RowGroup = npt.NDArray[np.int64] | range | tuple[int, int]
    _Pair = tuple[int, int, float, float, float, float]

_PAIR_CACHE_LIMIT = 8192


def _owner_groups(
    group: "_RowGroup", owners: "npt.NDArray[np.int64]"
) -> "dict[np.int64, list[tuple[int,int]]] | None":
    """Build a linear temporary index; keep positions, repeats, order."""
    if not any(owners[row] != owners[group[0]] for row in group):
        return None  # One physical element has no unrelated pairs to omit.
    result: dict[np.int64, list[tuple[int, int]]] = {}
    for position, row in enumerate(group):
        owner = owners[row]
        if owner != owner:
            return None  # Non-reflexive labels need the equality-based scan.
        result.setdefault(owner, []).append((position, row))
    return result


def _impulse_pair_coefficients(
    packed: "_Packed",
    group: "_RowGroup",
    owners: "npt.NDArray[np.int64] | None",
    base_count: int,
    minv: "npt.NDArray[np.float64]",
    nv: int,
    *,
    correlated_only: bool = True,
    _cross: Callable[[int, int], float | None] | None = None,
) -> "Iterator[_Pair]":
    """Yield original ordered mass-Gram coefficients, no velocity data."""
    offsets, vertices, gradients, diagonal, _ = packed
    by_owner = None
    # Tiny groups have at most sixteen candidate pairs; indexing costs more
    # than their original scan. This changes only the traversal workspace.
    if owners is not None and len(group) > 4 and any(row >= base_count for row in group):
        try:
            by_owner = _owner_groups(group, owners)
        except (MemoryError, TypeError):
            # Optional index failure releases its scratch before the scan.
            pass

    for jj, j in enumerate(group):
        if j < base_count:
            continue
        # Preserve every matching support slot (including multiplicity) and
        # its original order, without testing every nonmatching vertex
        # pair.
        support: dict[int, list[int]] = {}
        if _cross is None:
            for b in range(offsets[j], offsets[j + 1]):
                support.setdefault(vertices[b], []).append(b)
        peers = enumerate(group) if by_owner is None or owners is None else by_owner[owners[j]]
        for ii, i in peers:
            if (owners is not None and owners[i] != owners[j]) or (i >= base_count and ii >= jj):
                continue
            if _cross is not None:
                cross = _cross(i, j)
                if cross is None:
                    continue  # Candidate collection has no numerical result.
            else:
                cross = 0.0
                for a in range(offsets[i], offsets[i + 1]):
                    for b in support.get(vertices[a], ()):
                        for c in range(3):
                            cross += (float(gradients[a, c]) * float(gradients[b, c])) * float(
                                minv[vertices[a] + c * nv]
                            )
            si, sj = math.sqrt(diagonal[i]), math.sqrt(diagonal[j])
            rho = (cross / si) / sj
            if (
                not math.isfinite(rho)
                or (abs(rho) < 0.9 if correlated_only else cross == 0.0)
                or abs(rho) > 1.0 + 64.0 * math.ulp(1.0)
            ):
                continue
            # The mass Gram matrix is PSD. Separate rounded dot/norm sums
            # can put a nearly parallel pair a few ULPs outside [-1,1]. Use
            # its semidefinite limit, then let the unchanged full KKT
            # decide.
            rho = max(-1.0, min(1.0, rho))
            yield i, j, cross, si, sj, rho


def _apply_impulse_pairs(
    packed: "_Packed",
    pairs: "Iterable[_Pair]",
    minv: "npt.NDArray[np.float64]",
    velocity: "npt.NDArray[np.float64]",
    lam: "npt.NDArray[np.float64]",
) -> int:
    """Apply sequential two-coordinate updates, with fresh products."""
    offsets, vertices, gradients, diagonal, target = packed
    nv = len(velocity) // 3
    applied = 0

    def dot(k: "np.int64 | int") -> float:
        sl = slice(offsets[k], offsets[k + 1])
        vs, g = vertices[sl], gradients[sl]
        return float(
            (
                (g[:, 0] * velocity[vs] + g[:, 1] * velocity[vs + nv])
                + g[:, 2] * velocity[vs + 2 * nv]
            ).sum()
        )

    for i, j, cross, si, sj, rho in pairs:
        bi = ((dot(i) - target[i]) - diagonal[i] * lam[i] - cross * lam[j]) / si
        bj = ((dot(j) - target[j]) - diagonal[j] * lam[j] - cross * lam[i]) / sj

        def objective(x: float, y: float) -> float:
            return float(0.5 * ((x * x + 2.0 * rho * x * y) + y * y) + (bi * x + bj * y))

        x, y = si * lam[i], sj * lam[j]
        best = objective(x, y)
        candidates = [(0.0, 0.0), (max(0.0, -bi), 0.0), (0.0, max(0.0, -bj))]
        determinant = (1.0 - rho) * (1.0 + rho)
        if determinant > 0.0:
            candidates.append(((rho * bj - bi) / determinant, (rho * bi - bj) / determinant))
        for a, b in candidates:
            value = objective(a, b)
            if a >= 0.0 and b >= 0.0 and math.isfinite(value) and value < best:
                x, y, best = a, b, value
        for k, z, scale in ((i, x, si), (j, y, sj)):
            new = z / scale
            delta = new - lam[k]
            lam[k] = new
            for c in range(3):
                for a in range(offsets[k], offsets[k + 1]):
                    vertex = vertices[a] + c * nv
                    velocity[vertex] += (delta * gradients[a, c]) * minv[vertex]
        applied += 1
    return applied


def impulse_pair_sweep(
    packed: "_Packed",
    group: "_RowGroup",
    owners: "npt.NDArray[np.int64] | None",
    base_count: int,
    velocity: "npt.NDArray[np.float64]",
    minv: "npt.NDArray[np.float64]",
    lam: "npt.NDArray[np.float64]",
    *,
    _correlated_only: bool = True,
) -> int:
    """Minimize the dual exactly over pairs of correlated geometric rows.

    Only pairs on one physical element, involving an adaptive row, qualify.
    The 0.9 correlation screen chooses an accelerator, not an acceptance
    tolerance. Orthant faces and the feasible interior stationary point are
    compared; semidefinite pairs need no inverse. The private patch caller
    disables only this screen for every nonzero shared mass coupling. Final
    global KKT remains the acceptance gate. Arithmetic mirrors
    dynamics.hpp.
    """
    pairs = _impulse_pair_coefficients(
        packed,
        group,
        owners,
        base_count,
        minv,
        len(velocity) // 3,
        correlated_only=_correlated_only,
    )
    return _apply_impulse_pairs(packed, pairs, minv, velocity, lam)


def _pair_cross_batch(
    packed: "_Packed",
    minv: "npt.NDArray[np.float64]",
    nv: int,
    pairs: Sequence[tuple[int, int]],
    width: int,
) -> "npt.NDArray[np.float64]":
    """Independent sums in original slot-pair/component order, from +0.

    Accumulate sequentially within each pair; read before trailing padding.
    The caller bounds pair-count times width squared by 8,192.
    """
    import numpy as np

    offsets, vertices, gradients, _, _ = packed
    i, j = np.asarray(pairs, dtype=np.int64).T
    slots = np.arange(width)
    left = offsets[i, None] + slots
    right = offsets[j, None] + slots
    vl = vertices[np.minimum(left, len(vertices) - 1)]
    vr = vertices[np.minimum(right, len(vertices) - 1)]
    matches = vl[:, :, None] == vr[:, None, :]
    matches &= (left < offsets[i + 1, None])[:, :, None] & (right < offsets[j + 1, None])[
        :, None, :
    ]
    pair, a, b = np.nonzero(matches)
    ai, bj = offsets[i[pair]] + a, offsets[j[pair]] + b
    counts = np.bincount(pair, minlength=len(i))
    starts = np.r_[0, np.cumsum(counts)]
    positions = np.arange(len(pair)) - starts[pair]
    with np.errstate(all="ignore"):
        terms = (gradients[ai] * gradients[bj]) * minv[vertices[ai, None] + np.arange(3) * nv]
        values = np.zeros((len(i), 3 * int(counts.max(initial=0)) + 1))
        values[pair[:, None], 1 + 3 * positions[:, None] + np.arange(3)] = terms
        np.add.accumulate(values, axis=1, out=values)
    return np.asarray(values[np.arange(len(i)), 3 * counts], dtype=np.float64)


def _array_pair_cross(
    packed: "_Packed",
    group: "npt.NDArray[np.int64] | range",
    owners: "npt.NDArray[np.int64]",
    minv: "npt.NDArray[np.float64]",
    nv: int,
    *,
    base_count: int = 0,
) -> Callable[[int, int], float] | None:
    """Return an optional fixed-product lookup per immutable preparation.

    Candidate collection and final filtering use the same scalar iterator.
    Candidate count uses the existing cache limit. Exceeding it keeps
    scalar preparation, which can still cache fewer correlation-qualified
    pairs. Unsupported layouts or scratch pressure also keep scalar
    preparation.
    """
    import numpy as np

    offsets, vertices, gradients, diagonal, target = packed
    if (
        type(group) not in (range, np.ndarray)
        or not 16 <= len(group) <= _PAIR_CACHE_LIMIT
        or not all(
            type(a) is np.ndarray and a.dtype == dtype and a.flags.c_contiguous
            for a, dtype in (
                (offsets, np.int64),
                (vertices, np.int64),
                (gradients, np.float64),
                (diagonal, np.float64),
                (target, np.float64),
                (minv, np.float64),
                (owners, np.int64),
            )
        )
        or any(a.ndim != 1 for a in (offsets, vertices, diagonal, target, minv, owners))
        or not 16 <= len(diagonal) <= _PAIR_CACHE_LIMIT
        or len(diagonal) > 2 * len(group)
        or len(vertices) < 4 * len(diagonal)
        or offsets.shape != (len(diagonal) + 1,)
        or target.shape != diagonal.shape
        or owners.shape != diagonal.shape
        or gradients.shape != (len(vertices), 3)
        or minv.shape != (3 * nv,)
        or offsets[0] != 0
        or offsets[-1] != len(vertices)
        or np.any(offsets < 0)
        or np.any(offsets > len(vertices))
        or not np.isfinite(diagonal).all()
        or np.any(diagonal <= 0.0)
        or vertices.min(initial=0) < 0
        or vertices.max(initial=0) >= nv
    ):
        return None
    widths = np.diff(offsets)
    if np.any(widths < 4) or np.any(widths > 64):
        return None
    pairs = []

    def collect(i: int, j: int) -> None:
        pairs.append((i, j))
        if len(pairs) > _PAIR_CACHE_LIMIT:
            raise MemoryError("optional fixed pair product limit")
        return None

    try:
        # Visit exactly the original candidates without trial arithmetic.
        # Real products reach the unchanged filter on the second pass.
        for _ in _impulse_pair_coefficients(
            packed, group, owners, base_count, minv, nv, _cross=collect
        ):
            pass
        width = int(widths.max())
        block = min(128, 8192 // (width * width))
        products: dict[tuple[int, int], float] = {}
        for first in range(0, len(pairs), block):
            batch = pairs[first : first + block]
            values = _pair_cross_batch(packed, minv, nv, batch, width)
            products.update((key, float(value)) for key, value in zip(batch, values))
    except MemoryError:
        return None  # Scratch dies before scalar preparation restarts.
    return lambda i, j: products[i, j]


def _prepare_impulse_pairs(
    packed: "_Packed",
    group: "npt.NDArray[np.int64] | range",
    owners: "npt.NDArray[np.int64]",
    base_count: int,
    minv: "npt.NDArray[np.float64]",
    nv: int,
) -> "Callable[[npt.NDArray[np.float64], npt.NDArray[np.float64]], int] | None":
    """Prepare bounded coefficients for one immutable fixed-row solve only.

    No velocity/multiplier is retained. A fresh call is required after any
    row, mass or group change. Declining a cache preserves the streaming
    sweep.
    """
    try:
        cross = _array_pair_cross(packed, group, owners, minv, nv, base_count=base_count)
        pairs = tuple(
            islice(
                _impulse_pair_coefficients(
                    packed, group, owners, base_count, minv, nv, _cross=cross
                ),
                _PAIR_CACHE_LIMIT + 1,
            )
        )
        if len(pairs) <= _PAIR_CACHE_LIMIT:
            return partial(_apply_impulse_pairs, packed, pairs, minv)
    except (MemoryError, ValueError, TypeError, IndexError, ZeroDivisionError):
        pass  # Release optional preparation before the original sweep runs.
    return None


def impulse_patch_sweep(
    packed: "_Packed",
    velocity: "npt.NDArray[np.float64]",
    minv: "npt.NDArray[np.float64]",
    lam: "npt.NDArray[np.float64]",
) -> int:
    """Sparse shared-support pair blocks; caller serializes MPI owners.

    No element-colour restriction or correlation cutoff: this is only the
    stalled-solve fallback. The ordinary geometric sweep retains both
    screens.
    """
    offsets, vertices, *_ = packed
    incident: dict[int, list[int]] = {}
    for i in range(len(offsets) - 1):
        for node in vertices[offsets[i] : offsets[i + 1]]:
            incident.setdefault(int(node), []).append(i)
    pairs = sorted(
        {(i, j) for rows in incident.values() for k, j in enumerate(rows) for i in rows[:k]}
    )
    return sum(
        impulse_pair_sweep(packed, (i, j), None, 0, velocity, minv, lam, _correlated_only=False)
        for i, j in pairs
    )


# A single shared absolute tolerance is dimensionally meaningless across
# sites, so DC and KIN carry their own PHYSICAL bounds. DC's constraint is
# a singular-stretch RATE, KIN's a normal-gap RATE; both become velocities
# / rates only after division by dt.
def pgs_row_ok(
    lam_i: float, phi_i: float, D_i: float, atol_lam: float, atol_phi: float, *, rtol: float
) -> tuple[bool, float, float]:
    """Check THREE INDEPENDENT gates, each in its own units.

    It returns (converged, |R_i|, multiplier_scale).

      stationarity   |R| <= atol_lam + rtol*max(|lam|, |proj|) [multiplier]
      primal         phi >= -atol_phi                          [constraint]
      complementarity|lam*phi| <= |lam|*atol_phi + atol_lam*|phi|
                                  + atol_lam*atol_phi         [energy]

    with R = lam - max(0, lam - phi/D) and proj = max(0, lam - phi/D).

    The scale is the CURRENT/PROJECTED MULTIPLIER, never the raw slack
    |phi/D|. Scaling by raw slack could accept gross noncomplementarity:
    with lam=1, phi=1e10, D=1 the residual is 1 and the slack scale 1e10,
    so lam*phi = 1e10 would pass. atol_lam and atol_phi are SITE-SPECIFIC
    because DC multipliers are [kg.m^2/s] against a constraint RATE [1/s],
    while KIN multipliers are [N.s] against a VELOCITY [m/s]; one shared
    absolute tolerance would be dimensionally meaningless. Any nonfinite
    input, or D <= 0, is a hard failure, never a pass.
    """
    if not (
        math.isfinite(lam_i)
        and math.isfinite(phi_i)
        and math.isfinite(D_i)
        and math.isfinite(atol_lam)
        and math.isfinite(atol_phi)
    ):
        return False, float("inf"), 0.0
    if not (D_i > 0.0):
        return False, float("inf"), 0.0
    step = phi_i / D_i
    if not math.isfinite(step):
        return False, float("inf"), 0.0
    proj = max(0.0, lam_i - step)
    R = lam_i - proj
    if not math.isfinite(R):
        return False, float("inf"), 0.0
    scale = max(abs(lam_i), abs(proj))
    _bound = atol_lam + rtol * scale
    if not math.isfinite(_bound):
        return False, abs(R), scale
    ok_stat = abs(R) <= _bound
    ok_prim = phi_i >= -atol_phi
    # Complementarity WITHOUT forming products. The product form |lam*phi|
    # <= |lam|*atol_phi + atol_lam*|phi| + atol_lam*atol_phi overflows to
    # inf <= inf -> True on finite inputs (lam=phi=D=1e308, atol=1e298).
    # The ratio test is algebraically equivalent for nonzero L,P and cannot
    # overflow: divide through by L*P to get 1 <= a + b + a*b with a
    # = atol_lam/L, b = atol_phi/P. Degenerate and saturating cases are
    # handled FIRST so a*b is only ever formed when both factors are below
    # one.
    L = abs(lam_i)
    P = abs(phi_i)
    if L == 0.0 or P == 0.0:
        ok_comp = True  # product is exactly zero
    elif atol_lam >= L or atol_phi >= P:
        ok_comp = True  # a >= 1 or b >= 1 => a+b+a*b >= 1
    else:
        a = atol_lam / L
        b = atol_phi / P
        if not (math.isfinite(a) and math.isfinite(b)):
            return False, abs(R), scale
        ok_comp = (a + b + a * b) >= 1.0  # both < 1, so no overflow
    return bool(ok_stat and ok_prim and ok_comp), abs(R), scale


def _pgs_rows_ok(
    lam: "npt.NDArray[np.float64]",
    phi: "npt.NDArray[np.float64]",
    diagonal: "npt.NDArray[np.float64]",
    atol_lam: "npt.NDArray[np.float64]",
    atol_phi: "npt.NDArray[np.float64]",
    *,
    rtol: float,
) -> "tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64], npt.NDArray[np.float64]] | None":
    """Run the unchanged three scalar gates as an optional float64 batch.

    Callers pass at most 128 independent rows and use the scalar path on
    None. No velocity or multiplier is modified; unusual/error cases are
    deferred.
    """
    import numpy as np

    arrays = lam, phi, diagonal, atol_lam, atol_phi
    if (
        not all(
            type(a) is np.ndarray and a.dtype == np.float64 and a.shape == lam.shape for a in arrays
        )
        or lam.ndim != 1
        or len(lam) > 128
        or type(rtol) not in (float, np.float64)
        or np.geterr() != dict(divide="warn", over="warn", under="ignore", invalid="warn")
    ):
        return None
    if (
        not all(np.isfinite(a).all() for a in arrays)
        or not np.isfinite(rtol)
        or rtol < 0.0
        or np.any(diagonal <= 0.0)
        or np.any(atol_lam < 0.0)
        or np.any(atol_phi < 0.0)
    ):
        return None
    with np.errstate(all="ignore"):
        step = phi / diagonal
        trial = lam - step
        projected = np.maximum(0.0, trial)
        residual = np.abs(lam - projected)
        L = np.abs(lam)
        scale = np.maximum(L, np.abs(projected))
        bound = atol_lam + rtol * scale
        if not all(np.isfinite(a).all() for a in (step, trial, residual, scale, bound)):
            return None
        P = np.abs(phi)
        complementarity = (L == 0.0) | (P == 0.0) | (atol_lam >= L) | (atol_phi >= P)
        remaining = ~complementarity
        a = atol_lam[remaining] / L[remaining]
        b = atol_phi[remaining] / P[remaining]
        complementarity[remaining] = (a + b + a * b) >= 1.0
        good = (residual <= bound) & (phi >= -atol_phi) & complementarity
    return good, residual, scale
