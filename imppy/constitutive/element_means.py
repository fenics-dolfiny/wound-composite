"""Weighted element means with a shared positive-total-weight contract."""

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt


def block_indices(
    n: int, offsets: npt.ArrayLike, counts: npt.ArrayLike
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Admit a positive-length partition without narrowing indices."""
    offsets, counts = np.asarray(offsets), np.asarray(counts)
    for name, array in (("offsets", offsets), ("counts", counts)):
        if array.dtype.kind not in "iu" or np.any(array > np.iinfo(np.intp).max):
            raise IndexError(f"{name}: expected representable integer indices")
    if offsets.ndim != 1 or counts.ndim != 1 or len(offsets) != len(counts) + 1:
        raise ValueError("block partition: offsets(E+1), counts(E) required")
    if (
        offsets[0] != 0
        or offsets[-1] != n
        or np.any(offsets > n)
        or np.any(counts < 1)
        or np.any(offsets[1:] < offsets[:-1])
        or np.any(offsets[1:] - offsets[:-1] != counts)
    ):
        raise ValueError("counts must equal positive block lengths covering every point from zero")
    return offsets[:-1].astype(np.intp, copy=False), counts.astype(np.intp, copy=False)


def weighted_block_mean(
    values: npt.ArrayLike, weights: npt.ArrayLike, offsets: npt.ArrayLike, counts: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Reduce in NumPy reduceat order, then repeat each cell's mean.

    Callers own point-weight admission. A block with no
    positive total has no defined mean and must not acquire a floor value.
    """
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if values.ndim != 1 or weights.shape != values.shape:
        raise ValueError("block mean: matching one-dimensional values/weights required")
    start, counts = block_indices(len(values), offsets, counts)
    if not len(values):
        return np.empty(0, dtype=float)
    den = np.add.reduceat(weights, start)
    if np.any(den <= 0.0):
        raise ValueError(f"block mean: element {int(np.argmax(den <= 0.0))} has zero total weight")
    return np.repeat(np.add.reduceat(weights * values, start) / den, counts)


def _positive_group_means(
    values: npt.ArrayLike,
    weights: npt.ArrayLike,
    groups: npt.NDArray[np.integer[Any]],
    reduce: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
) -> npt.NDArray[np.float64]:
    """Strict means, retaining the caller's ordinary reduction order.

    Only exceptional products/numerators use a dimensionless reduction.
    Unresolved normalization or an unrepresentable result refuses; no
    volume floor changes the equation. Unrepresented group indices are
    harmless zeros.
    """
    values, weights = np.asarray(values, dtype=float), np.asarray(weights, dtype=float)
    if (
        values.ndim != 1
        or weights.shape != values.shape
        or groups.shape != values.shape
        or not np.all(np.isfinite(values))
        or not np.all(np.isfinite(weights))
        or np.any(weights < 0.0)
    ):
        raise ValueError(
            "positive mean requires matching finite values and nonnegative finite weights"
        )
    if not len(values):
        return np.empty(0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        den, products = reduce(weights), weights * values
        num = reduce(products)
        present = reduce(np.ones(len(values))) > 0.0
        if np.any(present & ((den <= 0.0) | ~np.isfinite(den))):
            raise ValueError(
                "positive mean requires finite positive total weight per represented element"
            )
        mean = np.zeros_like(den)
        np.divide(num, den, out=mean, where=present)
        tiny = np.finfo(float).tiny
        point_exception = (
            (weights != 0.0)
            & (values != 0.0)
            & ((np.abs(products) < tiny) | ~np.isfinite(products))
        )
        exceptional = present & (
            (reduce(point_exception.astype(float)) > 0.0)
            | ~np.isfinite(num)
            | ((num != 0.0) & (np.abs(num) < tiny))
        )
        if np.any(exceptional):
            maximum_w, maximum_v = np.zeros_like(den), np.zeros_like(den)
            np.maximum.at(maximum_w, groups, weights)
            np.maximum.at(maximum_v, groups, np.where(weights > 0.0, np.abs(values), 0.0))
            selected = exceptional[groups]
            wn, vn = np.zeros_like(weights), np.zeros_like(values)
            np.divide(weights, maximum_w[groups], out=wn, where=selected)
            np.divide(
                values,
                maximum_v[groups],
                out=vn,
                where=selected & (weights > 0.0) & (maximum_v[groups] > 0.0),
            )
            terms = wn * vn
            required = selected & (weights > 0.0) & (values != 0.0)
            if np.any(required & ((wn == 0.0) | (vn == 0.0) | (terms == 0.0))):
                raise FloatingPointError("positive mean has unresolved normalized products")
            numerator, denominator = reduce(terms), reduce(wn)
            # Restore the scale without first underflowing
            # numerator/denominator.
            mn, en = np.frexp(numerator)
            md, ed = np.frexp(denominator)
            mv, ev = np.frexp(maximum_v)
            restored = np.zeros_like(mean)
            np.divide(mn * mv, md, out=restored, where=exceptional)
            restored = np.ldexp(restored, en + ev - ed)
            mean[exceptional] = restored[exceptional]
        if np.any(present & ~np.isfinite(mean)):
            raise FloatingPointError("positive mean result is not finite")
    return mean


def positive_block_mean(
    values: npt.ArrayLike, weights: npt.ArrayLike, offsets: npt.ArrayLike, counts: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Return a finite positive-weight B-bar mean, repeated per block."""
    values = np.asarray(values, dtype=float)
    start, counts = block_indices(len(values), offsets, counts)
    groups = np.repeat(np.arange(len(counts)), counts)

    def reduce(array: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.add.reduceat(array, start)

    return np.repeat(_positive_group_means(values, weights, groups, reduce), counts)


def positive_label_mean(
    values: npt.ArrayLike, weights: npt.ArrayLike, groups: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Return a positive-weight label mean with bincount's ordered sums."""
    groups = np.asarray(groups)
    if groups.ndim != 1 or groups.dtype.kind not in "iu" or np.any(groups < 0):
        raise ValueError("positive mean requires nonnegative integer element labels")

    def reduce(array: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.bincount(groups, weights=array)  # type: ignore[return-value]

    mean = _positive_group_means(values, weights, groups, reduce)
    return mean[groups]  # type: ignore[no-any-return]
