"""Contact force/history reference arithmetic and accounting exports.

The numerical helpers and transfer guard remain in the native source stamp.
Host accounting has its own source owner; its accounting imports remain
available.
"""

from collections.abc import Callable, Iterator, Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

# Accounting names re-exported from here (ContactAccounting declares this
# module as its home, and callers import transfer_bound from it).
from .accounting import DELETION_SWEEP_COUNTERS as DELETION_SWEEP_COUNTERS
from .accounting import ContactAccounting as ContactAccounting
from .accounting import _check_sweep_deletion_E as _check_sweep_deletion_E
from .accounting_guards import transfer_bound as transfer_bound
from .endpoint_work import _bits, _from_bits, accurate_endpoint_work


def bind_endpoint_work(
    coordinates: npt.NDArray[np.float64], previous_coordinates: npt.NDArray[np.float64] | None
) -> Callable[..., Any] | None:
    """Borrow the completed original endpoints for sparse applied-map work.

    The callback returns the absorbed endpoint trapezoid, or its signed
    endpoint change. It includes all supplied nodal columns and their
    actual represented resultant. Explicit-increment-only callers keep
    their own arithmetic by leaving this callback absent.
    """
    if previous_coordinates is None:
        return None
    if (
        coordinates is None
        or coordinates.shape != previous_coordinates.shape
        or coordinates.ndim != 2
        or coordinates.shape[1] != 3
    ):
        raise ValueError("original contact work endpoint layouts differ")

    def work(
        before: dict[int, npt.NDArray[np.float64]],
        after: dict[int, npt.NDArray[np.float64]] | None,
        *,
        difference: bool = False,
    ) -> float:
        def terms() -> Iterator[tuple[float, float, float, int, int]]:
            for force_map, sign in ((before, 1 if difference else -1), (after, -1)):
                for node, force in (force_map or {}).items():
                    node = int(node)
                    if node < 0 or node >= len(coordinates) or len(force) != 3:
                        raise ValueError("invalid original contact work force map")
                    for component in range(3):
                        yield (
                            float(force[component]),
                            float(coordinates[node, component]),
                            float(previous_coordinates[node, component]),
                            sign,
                            -1,
                        )

        return accurate_endpoint_work(terms)

    return work


# Construction and forgetting use the same ordered episode schema.
ENGAGEMENT_FIELDS = (
    "g",
    "face",
    "E",
    "fn_prev",
    "last_active",
    "last_active_t",  # physical time of the last active step
    "cap",  # cap flag at the previous endpoint
    "w",
    "verts",  # weights/vertices of the material point
    "closed_at",  # node -> (step, released_Et) at first closure inside grace
    "g0",  # fixed under load except passive material-removal unloading
    "Kn",
)  # positive volume-based stiffness, fixed per episode


def engage_state_new(nodal: bool = True) -> dict[str, dict[Any, Any]]:
    """Create a fresh nodal episode schema with its stiffness history."""
    if not nodal:
        raise ValueError("nodal contact history requires nodal=True and a stored stiffness K_n")
    return {name: {} for name in ENGAGEMENT_FIELDS}


def pair_force_map(
    slave: int,
    verts: list[int | np.int64],
    weights: npt.NDArray[np.float64],
    force_slave: npt.ArrayLike,
) -> dict[int, npt.NDArray[np.float64]]:
    """Sparse global nodal force distribution for one contact pair."""
    out = {int(slave): np.asarray(force_slave, dtype=float).copy()}
    for _vn, _wj in zip(verts, weights):
        _vn = int(_vn)
        _fj = -float(_wj) * np.asarray(force_slave, dtype=float)
        out[_vn] = out.get(_vn, np.zeros(3)) + _fj
    return out


def nodal_force_work(
    force_map: Mapping[int, npt.NDArray[np.float64]], du_nodes: npt.NDArray[np.float64]
) -> float:
    """Sum F_i dot Delta-u_i for a sparse global nodal force map.

    The force vector is the SECOND operand of the
    dot, and a COPY: OpenBLAS sums a 3-vector dot in an order that depends
    on the address of its second operand, du_nodes[i] is a row view whose
    alignment alternates with the parity of i, and a caller's force value
    could be a view too. The copy is aligned, so the sum is a function of
    the values alone (the solver's maps hold fresh arrays, for which the
    copy changes nothing).
    """
    return float(
        sum(np.dot(du_nodes[int(_n)], np.array(_f, dtype=float)) for _n, _f in force_map.items())
    )


def damper_work(
    prev_damp: npt.NDArray[np.float64] | None,
    cur_damp: npt.NDArray[np.float64],
    du_vec: npt.NDArray[np.float64] | None,
    *,
    coordinates: npt.NDArray[np.float64] | None = None,
    previous_coordinates: npt.NDArray[np.float64] | None = None,
) -> tuple[float, ...]:
    """Absorbed trapezoidal work of the published endpoint damping maps.

    With both original coordinate fields, work is rounded once after all
    signed half-force terms. The separate scale is a finite outward upper
    bound on the sum of absolute component trapezoids, used only for the
    existing roundoff-aware injection check. All supplied nodal columns and
    their represented resultant are retained. Explicit-increment-only
    callers preserve their defined arithmetic. No previous force gives (0,
    0).
    """
    if prev_damp is None:
        return 0.0, 0.0
    if previous_coordinates is None:
        if du_vec is None:
            raise ValueError("damping work requires a displacement increment or both endpoints")
        fmid = 0.5 * (np.asarray(prev_damp, dtype=float) + np.asarray(cur_damp, dtype=float))
        return -float(np.dot(fmid, du_vec)), float(np.sum(np.abs(fmid * du_vec)))
    if (
        coordinates is None
        or coordinates.shape != previous_coordinates.shape
        or coordinates.ndim != 2
        or coordinates.shape[1] != 3
    ):
        raise ValueError("original damping work endpoint layouts differ")
    before = np.asarray(prev_damp, dtype=float).reshape(-1)
    after = np.asarray(cur_damp, dtype=float).reshape(-1)
    n = len(coordinates)
    if before.size != 3 * n or after.size != before.size:
        raise ValueError("original damping work force layouts differ")

    def components() -> Iterator[tuple[float, float, float, float, bool, bool]]:
        for column in range(before.size):
            component, node = divmod(column, n)
            a, b = float(before[column]), float(after[column])
            now = float(coordinates[node, component])
            old = float(previous_coordinates[node, component])
            ab, bb, nb, ob = _bits(a), _bits(b), _bits(now), _bits(old)
            if any(((bits >> 52) & 0x7FF) == 0x7FF for bits in (ab, bb, nb, ob)):
                raise ValueError("nonfinite endpoint damping work input")
            # Use bits: a represented subnormal must survive DAZ/FTZ modes.
            az, bz = (ab & 0x7FFFFFFFFFFFFFFF) == 0, (bb & 0x7FFFFFFFFFFFFFFF) == 0
            same = nb == ob or ((nb & 0x7FFFFFFFFFFFFFFF) == 0 and (ob & 0x7FFFFFFFFFFFFFFF) == 0)
            if not ((az and bz) or same):
                yield a, b, now, old, az, bz

    def signed_terms() -> Iterator[tuple[float, float, float, int, int]]:
        for a, b, now, old, az, bz in components():
            if not az:
                yield a, now, old, -1, -1
            if not bz:
                yield b, now, old, -1, -1

    work = accurate_endpoint_work(signed_terms)

    def absolute_upper(value: float) -> float:
        bits = _bits(value) & 0x7FFFFFFFFFFFFFFF
        if bits >= 0x7FEFFFFFFFFFFFFF:
            raise ValueError("endpoint damping work scale exceeds finite enclosure range")
        return _from_bits(bits + 1)

    absolute = []
    for a, b, now, old, _az, _bz in components():

        def terms() -> Iterator[tuple[float, float, float, int, int]]:
            yield a, now, old, 1, -1
            yield b, now, old, 1, -1

        absolute.append(absolute_upper(accurate_endpoint_work(terms)))
    if not absolute:
        return work, 0.0

    def scale_terms() -> Iterator[tuple[float, float, float, int, int]]:
        for value in absolute:
            yield value, 1.0, 0.0, 1, 0

    return work, absolute_upper(accurate_endpoint_work(scale_terms))


def scaled_force_map(
    force_map: dict[int, npt.NDArray[np.float64]], scale: float
) -> dict[int, npt.NDArray[np.float64]]:
    return {int(_n): float(scale) * np.asarray(_f, dtype=float) for _n, _f in force_map.items()}
