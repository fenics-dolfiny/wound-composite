"""Correctly rounded work of represented forces and endpoint coordinates.

The replayable factory yields ``(force, now, old, sign, exponent)`` scalar
terms.  The exact real target is their sum ``sign * force * (now-old) *
2**exponent``; sign is +/-1 and exponent is 0 or -1.  In particular, both
trapezoid maps belong in one factory, before either half/map is rounded.
No force-resultant or common-translation term is removed.

The ordinary path uses error-free transforms only in their checked domain.
Its residual enclosure must fit strictly in one binary64 rounding cell.
Uncertain cells, exceptional ranges and unsupported floating environments
replay the ORIGINAL operands into an integer dyadic accumulator.  That path
encodes round-to-nearest/ties-to-even explicitly, independent of the host
rounding/underflow mode.  The factory must be synchronous and replayable;
it must not mutate its operand source between calls.
"""

import math
import struct
from collections.abc import Callable, Iterable
from typing import Any

_SIGN = 1 << 63
_FRACTION = (1 << 52) - 1
_EXPONENT = 0x7FF
_BASE = -2149  # two minimum subnormal operands and the allowed half factor
_SPLITTER = 134217729.0  # 2**27 + 1


class _Replay(Exception):
    pass


def _bits(value: float) -> int:
    bits: int = struct.unpack("=Q", struct.pack("=d", value))[0]
    return bits


def _from_bits(bits: int) -> float:
    value: float = struct.unpack("=d", struct.pack("=Q", bits))[0]
    return value


def _finite(value: float) -> bool:
    return ((_bits(value) >> 52) & _EXPONENT) != _EXPONENT


def _supported_arithmetic() -> bool:
    # Runtime operations, not folded literals.  The three ties distinguish
    # the four IEEE rounding modes; the bit comparison detects FTZ and DAZ.
    one = _from_bits(0x3FF0000000000000)
    half_ulp = _from_bits(0x3CA0000000000000)
    if (
        one + half_ulp != one
        or -one - half_ulp != -one
        or one + 3.0 * half_ulp != one + 4.0 * half_ulp
    ):
        return False
    tiny = _from_bits(1)
    return _bits(tiny + tiny) == 2


def _two_sum(a: float, b: float) -> tuple[float, ...]:
    value = a + b
    other = value - a
    left = value - other
    right = b - other
    error = (a - left) + right
    if not all(map(math.isfinite, (value, other, left, right, error))):
        raise _Replay
    return value, error


def _scaled_product(a: float, b: float, exponent: int) -> tuple[float, ...]:
    """Return the exact product expansion (Dekker), or raise _Replay."""
    if a == 0.0 or b == 0.0:
        return 0.0, 0.0
    am, ae = math.frexp(a)
    bm, be = math.frexp(b)
    ac = _SPLITTER * am
    ah = ac - (ac - am)
    al = am - ah
    bc = _SPLITTER * bm
    bh = bc - (bc - bm)
    bl = bm - bh
    value = am * bm
    error1 = value - ah * bh
    error2 = error1 - al * bh
    error3 = error2 - ah * bl
    error = al * bl - error3
    shift = ae + be + exponent
    try:
        high = math.ldexp(value, shift)
        low = math.ldexp(error, shift)
        # Scaling down is only rounded in the subnormal range.  Reversing
        # that scaling is exact; equality therefore proves no bit was lost.
        if (
            not math.isfinite(high)
            or not math.isfinite(low)
            or math.ldexp(high, -shift) != value
            or math.ldexp(low, -shift) != error
        ):
            raise _Replay
    except OverflowError:
        raise _Replay from None
    return high, low


def _term(values: tuple[float, float, float, int, int]) -> tuple[float, float, float, int, int]:
    force, now, old, sign, exponent = values
    force, now, old = float(force), float(now), float(old)
    if not (_finite(force) and _finite(now) and _finite(old)):
        raise ValueError("endpoint work requires finite original operands")
    if sign not in (-1, 1) or exponent not in (0, -1):
        raise ValueError("endpoint work requires sign +/-1 and exponent 0 or -1")
    return force, now, old, sign, exponent


def _fast(factory: Callable[..., Any]) -> float:
    high = low = bound = 0.0
    for values in factory():
        force, now, old, sign, exponent = _term(values)
        delta, delta_error = _two_sum(now, -old)
        for difference in (delta, delta_error):
            product, product_error = _scaled_product(force, difference, exponent)
            if sign == -1:
                product, product_error = -product, -product_error
            high, high_error = _two_sum(high, product)
            for correction in (high_error, product_error):
                low, low_error = _two_sum(low, correction)
                if low_error != 0.0:
                    bound = (
                        abs(low_error)
                        if bound == 0.0
                        else math.nextafter(bound + abs(low_error), math.inf)
                    )
                    if not math.isfinite(bound):
                        raise _Replay
    value, tail = _two_sum(high, low)
    if tail == 0.0 and bound == 0.0:
        return 0.0 if value == 0.0 else value
    if value == 0.0:
        raise _Replay
    before = math.nextafter(value, -math.inf)
    after = math.nextafter(value, math.inf)
    if not math.isfinite(before) or not math.isfinite(after):
        raise _Replay
    down_gap, up_gap = value - before, after - value
    down_half, up_half = 0.5 * down_gap, 0.5 * up_gap
    if down_half == 0.0 or up_half == 0.0 or 2.0 * down_half != down_gap or 2.0 * up_half != up_gap:
        raise _Replay
    lower, upper = tail, tail
    if bound != 0.0:
        lower = math.nextafter(tail - bound, -math.inf)
        upper = math.nextafter(tail + bound, math.inf)
    if lower > -down_half and upper < up_half:
        return value
    raise _Replay


def _decode(value: float) -> tuple[int, int]:
    bits = _bits(value)
    exponent = (bits >> 52) & _EXPONENT
    mantissa = bits & _FRACTION
    if exponent:
        mantissa |= 1 << 52
        power = exponent - 1075
    else:
        power = -1074
    return (-mantissa if bits & _SIGN else mantissa), power


def _rounded_quotient(integer: int, shift: int) -> int:
    high = integer >> shift
    remainder = integer - (high << shift)
    half = 1 << (shift - 1)
    return high + int(remainder > half or (remainder == half and high & 1))


def _encode(total: int) -> float:
    if total == 0:
        return 0.0
    sign = _SIGN if total < 0 else 0
    integer = abs(total)
    length = integer.bit_length()
    exponent = length - 1 + _BASE
    if exponent < -1022:
        # This also handles a rounded carry into the smallest normal.
        fraction = _rounded_quotient(integer, -1074 - _BASE)
        return _from_bits(sign | fraction)
    mantissa = _rounded_quotient(integer, length - 53)
    if mantissa == 1 << 53:
        mantissa >>= 1
        exponent += 1
    if exponent > 1023:
        raise OverflowError("nonfinite correctly rounded endpoint work")
    return _from_bits(sign | ((exponent + 1023) << 52) | (mantissa - (1 << 52)))


def _exact(factory: Callable[[], Iterable[tuple[float, float, float, int, int]]]) -> float:
    total = 0
    for values in factory():
        force, now, old, sign, exponent = _term(values)
        fm, fe = _decode(force)
        for point, direction in ((now, sign), (old, -sign)):
            pm, pe = _decode(point)
            total += (direction * fm * pm) << (fe + pe + exponent - _BASE)
    return _encode(total)


def accurate_endpoint_work(term_factory: Callable[..., Any]) -> float:
    """Return unique RN/ties-even of the complete real scalar term sum.

    A finite-input sum whose correctly rounded result overflows raises
    OverflowError. Invalid coefficients/nonfinite originals raise
    ValueError. Every other unsupported fast-path case is resolved by exact
    replay.
    """
    if _supported_arithmetic():
        try:
            return _fast(term_factory)
        except _Replay:
            pass
    return _exact(term_factory)
