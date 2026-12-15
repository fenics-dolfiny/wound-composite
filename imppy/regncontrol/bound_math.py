"""Finite nonnegative bound arithmetic; ordinary associations unchanged."""

import numpy as np
import numpy.typing as npt


def gradient_values(values: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Keep the original values when preparing a float64 gradient bound."""
    a = np.asarray(values)
    if a.dtype.kind not in "iuf":
        raise ValueError("gradient bound requires real numeric inputs")
    if a.dtype.kind == "f" and isinstance(values, (list, tuple)):
        # NumPy can round integers while inferring a mixed sequence's
        # dtype. Check the original scalars for that loss.
        for value in np.asarray(values, dtype=object).flat:
            if isinstance(value, (int, np.integer)) and int(value) != float(value):
                raise ValueError("gradient bound input loses precision in float64")
    if a.itemsize <= (8 if a.dtype.kind == "f" else 4):
        return a.astype(float, copy=False)

    # Compare in the original dtype. A mixed integer/float comparison
    # would round both sides to float64 and miss the loss above 2**53.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        converted = a.astype(float)
        if not np.array_equal(converted.astype(a.dtype), a):
            raise ValueError("gradient bound input loses precision in float64")
    return converted


def norm3(values: npt.ArrayLike) -> npt.NDArray[np.float64]:
    a = np.asarray(values)
    if a.dtype.kind not in "iuf":
        raise ValueError("bound norm requires real numeric components")
    # Squaring in a narrower dtype can underestimate the stability bound.
    a = a.astype(float, copy=False)
    if a.shape[-1:] != (3,) or np.any(~np.isfinite(a)):
        raise ValueError("bound norm requires finite three-component vectors")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        square = (a[..., 0] * a[..., 0] + a[..., 1] * a[..., 1]) + a[..., 2] * a[..., 2]
        result = np.asarray(np.sqrt(square))
    largest = np.max(np.abs(a), axis=-1)
    recover = (largest > 0.0) & ((square < np.finfo(float).tiny) | ~np.isfinite(square))
    if np.any(recover):
        rows = np.abs(a[recover])
        scale = largest[recover]
        axis = np.count_nonzero(rows, axis=-1) == 1
        upper = scale.copy()
        if np.any(~axis):
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                ratios = np.nextafter(rows[~axis] / scale[~axis, None], np.inf)
                ratios[rows[~axis] == 0.0] = 0.0
                squares = np.nextafter(ratios * ratios, np.inf)
                squares[ratios == 0.0] = 0.0
                total = np.nextafter(squares[:, 0] + squares[:, 1], np.inf)
                total = np.nextafter(total + squares[:, 2], np.inf)
                root = np.nextafter(np.sqrt(total), np.inf)
                upper[~axis] = np.nextafter(scale[~axis] * root, np.inf)
        result[recover] = upper
    return result


def positive_product(*factors: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Multiply left to right, rounding an exceptional result upward.

    Every input must be finite, including inputs multiplied by exact zero.
    Truly nonrepresentable positive results remain infinity for bound
    refusal.
    """
    if not factors:
        raise ValueError("bound product requires at least one factor")
    arrays = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in factors))
    if any(np.any(~np.isfinite(a) | (a < 0.0)) for a in arrays):
        raise ValueError("bound product requires finite nonnegative factors")
    result = arrays[0].copy()
    recover = np.zeros(result.shape, dtype=bool)
    zero = arrays[0] == 0.0
    for factor in arrays[1:]:
        old = result
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            result = np.asarray(old * factor)
        recover |= (
            (old > 0.0) & (factor > 0.0) & ((result < np.finfo(float).tiny) | ~np.isfinite(result))
        )
        zero |= factor == 0.0
    recover &= ~zero
    if np.any(recover):
        mantissa, exponent = np.frexp(arrays[0][recover])
        for factor in arrays[1:]:
            value, power = np.frexp(factor[recover])
            mantissa = np.nextafter(mantissa * value, np.inf)
            exponent += power
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            result[recover] = np.nextafter(np.ldexp(mantissa, exponent), np.inf)
    result[zero] = 0.0
    return result
