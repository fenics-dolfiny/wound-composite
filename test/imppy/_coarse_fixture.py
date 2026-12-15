"""An interleaved projection with three constraints and a pinned DOF."""

from __future__ import annotations

from collections.abc import Callable
from typing import NotRequired, TypedDict

import numpy as np
import numpy.typing as npt

from imppy.regncontrol import kernels
from imppy.regncontrol.distributed import DistributedRegnControl

_F64 = npt.NDArray[np.float64]
_I64 = npt.NDArray[np.int64]

# Each row binds at FINAL. With the inverse masses below, the impulse
# G.T @ DUAL gives exactly FINAL - INITIAL after mass inversion. All
# multipliers are positive, so this is the unique minimum mass correction.
INITIAL = np.array([0.5, 1.25, -0.25, 0.5, -1.0, -0.5, 7.0, -3.0, 9.0])
FINAL = np.array([2.0, 1.0, -1.0, 0.5, -1.0, 1.5, 7.0, -3.0, 9.0])
DUAL = np.array([2.0, 0.5, 1.0])


class Projection(TypedDict):
    packed: tuple[_I64, _I64, _F64, _F64, _F64]
    initial: _F64
    inverse_mass: _F64
    workspace: kernels.PreparedImpulse
    parallel: DistributedRegnControl | None
    solve_coarse: Callable[..., object] | None
    atol_lam: _F64
    atol_phi: _F64
    rtol: float
    budget: int
    labels_fill: Callable[..., object] | None
    csr_fill: Callable[..., object] | None
    previous_velocity: NotRequired[_F64]
    current_iterate: NotRequired[tuple[_F64, _F64]]


def projection(rows: tuple[int, ...] = (0, 1, 2)) -> Projection:
    """Prepare selected constraints with the original physical operator."""
    # x0 - x1 >= 1, y2 - y0 >= 1 and x1 - x2 >= 2. The middle row
    # shares vertices but no free component with the others. y0 is pinned.
    x = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    constraints = [
        (np.array([0, 1], np.int64), x, 1.0, 1.0),
        (np.array([2, 0], np.int64), x[:, [1, 0, 2]], 4.0, 1.0),
        (np.array([1, 2], np.int64), x, 1.0, 2.0),
    ]
    packed = kernels.pack_impulse_rows([constraints[i] for i in rows])
    inverse = np.array([0.75, 0.25, 0.75, 0.0, 1.0, 4.0, 1.0, 1.0, 1.0])
    op = kernels.cpp_kernels(1)
    prepare = op.prepare_impulse
    assert prepare is not None
    ids = np.arange(len(rows), dtype=np.int64)
    tol = np.full(len(rows), 1.0e-10)
    workspace = prepare(
        packed, inverse, ids, len(ids), [ids] if len(rows) else [], tol, tol, 1.0e-10
    )
    return Projection(
        packed=packed,
        initial=INITIAL.copy(),
        inverse_mass=inverse,
        workspace=workspace,
        parallel=None,
        solve_coarse=op.coarse_projection,
        atol_lam=tol,
        atol_phi=tol,
        rtol=1.0e-10,
        budget=2,
        labels_fill=op.coarse_labels,
        csr_fill=op.coarse_csr_fill,
    )
