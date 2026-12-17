"""Exact point proofs required by two numerical cell-removal policies.

A floating whole-cell classification selects a candidate; it never alone
proves irreversible removal. Original binary64 coordinates are interpreted
as exact rationals and checked at cell corners or recovered reference-cell
points.

proven_fold checks det(J_current)*sign(det(J_reference)) <= 0. This is the
actual-fold proof used for an unselected deformable projectile. A positive
but low Jacobian or an unproved floating violation is declared separately.

proven_threshold checks the oriented current Jacobian against min_ratio
times the reference magnitude. Selected-body geometric erosion uses this
configured threshold, which can remove cells whose Jacobian is positive.
Both policies are numerical removal criteria, not material failure models.

The hexahedral map uses [-1,1]^3, the wedge a unit triangle times [-1,1],
and an affine tetrahedron has a constant determinant. Polynomial bounds are
not point witnesses; recovered points are rechecked on the original map.
"""

from fractions import Fraction

import numpy as np
import numpy.typing as npt

from imppy.cpp._exact_binary64 import binary64
from imppy.fem import validity as _validity
from imppy.fem._exact_cell import _HEX_SIGNS
from imppy.fem._exact_cell import _determinant as _det_at

_WEDGE_CORNERS = [(0, 0, -1), (1, 0, -1), (0, 1, -1), (0, 0, 1), (1, 0, 1), (0, 1, 1)]


def _cell_pair(
    reference: npt.ArrayLike, trial: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    original, current = np.asarray(reference), np.asarray(trial)
    if original.shape != current.shape or original.shape not in ((4, 3), (6, 3), (8, 3)):
        raise ValueError("exact proof needs matching (4, 6 or 8, 3) cell corners")
    if original.dtype.kind not in "fiu" or current.dtype.kind not in "fiu":
        raise ValueError("exact proof requires real cell coordinates")
    return np.asarray(original, dtype=np.float64), np.asarray(current, dtype=np.float64)


def _proof_inputs(
    reference: npt.ArrayLike, trial: npt.ArrayLike, min_ratio: float, max_depth: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
    if (
        not np.isfinite(min_ratio)
        or not 0.0 <= min_ratio <= 1.0
        or type(max_depth) is not int
        or not 0 <= max_depth <= 8
    ):
        raise ValueError("invalid exact cell proof policy")
    original, current = _cell_pair(reference, trial)
    if not (np.all(np.isfinite(original)) and np.all(np.isfinite(current))):
        return None
    return original, current


def _exact(X: npt.NDArray[np.float64]) -> tuple[tuple[Fraction, ...], ...]:
    return tuple(tuple(binary64(c) for c in row) for row in X)


def _corners(n: int) -> list[tuple[Fraction, ...]]:
    if n == 8:
        return [tuple(Fraction(s) for s in row) for row in _HEX_SIGNS]
    if n == 6:
        return [tuple(Fraction(s) for s in row) for row in _WEDGE_CORNERS]
    if n == 4:
        return [(Fraction(0), Fraction(0), Fraction(0))]
    raise ValueError(f"unsupported cell with {n} corners; expected 8, 6 or 4")


def exact_corner_values(
    reference: npt.NDArray[np.float64], trial: npt.NDArray[np.float64]
) -> list[Fraction]:
    """Return det J_current * sign(det J_reference) per corner, exactly."""
    R, X = map(_exact, _cell_pair(reference, trial))
    out = []
    for p in _corners(len(X)):
        ref = _det_at(R, p)
        out.append(_det_at(X, p) * (1 if ref > 0 else -1 if ref < 0 else 0))
    return out


def _witness(
    reference: npt.NDArray[np.float64],
    trial: npt.NDArray[np.float64],
    min_ratio: float,
    max_depth: int,
) -> tuple[Fraction, ...] | None:
    """Return a finite point inside the original reference cell."""
    n = len(reference)
    if n == 4:  # Constant determinant, already evaluated at a vertex.
        return None
    reference, trial = reference[None], trial[None]
    scale = (_validity.hex_ref if n == 8 else _validity.wedge_ref)(reference)
    if not np.all(np.isfinite(scale)) or np.any(scale == 0.0):
        return None
    coefficients = _validity.cell_coefficients(reference) / scale[:, None]
    cell_classification, _, points = _validity.cell_witness(
        trial, coefficients, scale, max_depth, min_ratio
    )
    if cell_classification[0] != -1 or points.shape != (1, 3):
        return None
    point = points[0]
    if point.dtype.kind not in "fiu" or not np.all(np.isfinite(point)):
        return None
    # Compare in exact arithmetic, including the wedge's sloping edge.
    p = tuple(binary64(c) for c in point)
    if n == 8:
        inside = all(-1 <= c <= 1 for c in p)
    else:
        inside = p[0] >= 0 and p[1] >= 0 and p[0] + p[1] <= 1 and -1 <= p[2] <= 1
    return p if inside else None


def proven_threshold(
    reference: npt.ArrayLike, trial: npt.ArrayLike, *, min_ratio: float, max_depth: int
) -> bool:
    """Prove a Jacobian-ratio violation at a point of the cell map.

    Floating cell classifications only select candidates for irreversible
    erosion. Corners and a recovered witness are checked against the
    ORIGINAL binary64 coordinates in exact rational arithmetic; a negative
    coefficient bound is never a point witness. No proof leaves the
    caller's mandatory guard active. A witness is a natural-coordinate
    location, not necessarily a material integration point. False means no
    violation was proved, not cell acceptance. This does not certify the
    complementary whole-cell positive statement.
    """
    pair = _proof_inputs(reference, trial, min_ratio, max_depth)
    if pair is None:
        return False
    R, X = map(_exact, pair)
    threshold = binary64(min_ratio)

    def violates(p: tuple[Fraction, ...]) -> bool:
        ref = _det_at(R, p)
        return ref != 0 and (_det_at(X, p) - threshold * ref) * (1 if ref > 0 else -1) <= 0

    if any(violates(p) for p in _corners(len(X))):
        return True
    witness = _witness(*pair, min_ratio, max_depth)
    return witness is not None and violates(witness)


def proven_fold(
    reference: npt.ArrayLike, trial: npt.ArrayLike, *, min_ratio: float, max_depth: int
) -> tuple[bool, dict[str, float | str | None]]:
    """Return (proven, detail) for an exact fold at a corner or witness.

    A non-finite coordinate proves nothing (False).
    """
    pair = _proof_inputs(reference, trial, min_ratio, max_depth)
    if pair is None:
        return False, dict(min_value=None)
    R, X = map(_exact, pair)
    points = [("corner", p) for p in _corners(len(X))]
    # Evaluate witnesses at both min_ratio and zero: a compressed positive
    # corner can end the thresholded search before a genuine fold is found.
    # Every candidate is checked exactly, so the extra search adds only
    # proofs.
    for threshold in (min_ratio, 0.0) if min_ratio != 0.0 else (0.0,):
        witness = _witness(*pair, threshold, max_depth)
        if witness is not None:
            points.append(("witness", witness))
    smallest = None
    for kind, p in points:
        ref = _det_at(R, p)
        if ref == 0:
            continue
        value = _det_at(X, p) * (1 if ref > 0 else -1)
        if value <= 0:
            return True, dict(point=kind, value=float(value))
        smallest = value if smallest is None else min(smallest, value)
    return False, dict(min_value=None if smallest is None else float(smallest))
