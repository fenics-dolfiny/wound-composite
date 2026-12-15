"""Constant-storage accumulation of the accepted integration increments."""

import math


def advance_time(time: float, dt: float, remainder: float = 0.0) -> tuple[float, float]:
    """Propose a rounded endpoint and its uncommitted low-order remainder.

    Only a successful mechanical commit publishes either returned value.
    The remainder recovers rounding lost by previous additions; it neither
    changes the selected physical increment nor snaps the state to a
    requested target. All inputs and arithmetic are replicated scalars
    under MPI.
    """
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("clock increment must be finite and positive")
    endpoint = math.fsum((time, remainder, dt))
    # Subtract from the larger positive addend first: the nearby
    # subtraction is exact (Sterbenz), while fsum retains the remaining
    # cancellation.
    major, minor = (time, dt) if time >= dt else (dt, time)
    residual = math.fsum((major - endpoint, minor, remainder))
    return endpoint, residual
