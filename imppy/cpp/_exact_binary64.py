"""Exact rational value of an original finite IEEE binary64 operand."""

from fractions import Fraction
from struct import pack, unpack


def binary64(value: float) -> Fraction:
    """Decode bits without floating normalization, even under DAZ/FTZ."""
    bits = unpack("=Q", pack("=d", float(value)))[0]
    exponent = (bits >> 52) & 0x7FF
    if exponent == 0x7FF:
        raise ValueError("nonfinite exact binary64 input")
    significand = bits & ((1 << 52) - 1)
    if exponent:
        significand |= 1 << 52
    if not significand:
        return Fraction(0)
    if bits >> 63:
        significand = -significand
    shift = int(exponent) - 1075 if exponent else -1074
    return Fraction(significand << shift) if shift >= 0 else Fraction(significand, 1 << -shift)
