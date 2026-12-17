"""Unit cells and independent arrays for material kernel tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from imppy.fem.operators import Geometry

_F64 = npt.NDArray[np.float64]


def material_cells(count: int = 1) -> tuple[npt.NDArray[np.float64], Geometry]:
    """Build fresh, disconnected unit cubes for point histories."""
    from _mesh_fixture import tensor_hex_vertices

    from imppy.fem.operators import CellBatch, build_geometry, standard_rule

    x = tensor_hex_vertices()
    if count > 1:
        shifts = np.zeros((count, 3))
        shifts[:, 0] = 2 * np.arange(count)
        x = np.tile(x, (count, 1)) + np.repeat(shifts, 8, axis=0)
    batch = CellBatch("hexahedron", np.arange(8 * count).reshape(count, 8))
    return x, build_geometry(x, [batch], {"hexahedron": standard_rule("hexahedron")})


def multiplicative_inputs(n: int, *, tensors: bool, release: bool) -> dict[str, Any]:
    """Fresh point arrays shared by the batch and workspace checks."""

    def constant(value: float) -> _F64:
        return np.full(n, value, dtype=float)

    identity = np.broadcast_to(np.eye(3), (n, 3, 3))
    strength = dict(A=3e8, B=2e8, n=0.5, C=0.01, m=1.0, epsdot0=1.0, eqp_cap=np.inf)
    return dict(
        F=identity.copy(),
        cpinv=identity.copy(),
        eqp=constant(0.1),
        dt=1e-6,
        mu=constant(8e10),
        kappa=constant(1.6e11),
        jc=SimpleNamespace(**{key: constant(value) for key, value in strength.items()}),
        use_rate=True,
        allow=np.ones(n, dtype=bool),
        j_comp_min=0.3,
        j_min=0.02,
        want_tensors=tensors,
        want_release=release,
        J_vol=constant(1.05),
    )


def hypo_inputs(
    n: int, *, shear: npt.ArrayLike, trace: _F64 | None, points_per_cell: int = 1
) -> tuple[dict[str, object], tuple[_F64, ...]]:
    """Prepare a unit step with K=10, mu=5 and unit initial yield."""
    cells, remainder = divmod(n, points_per_cell)
    assert remainder == 0
    deviator = np.zeros((n, 3, 3))
    deviator[:, 0, 1] = deviator[:, 1, 0] = shear
    names = ("p", "seq", "eqp", "s11", "s22", "s33", "s12", "s23", "s13")
    history = {name: np.zeros(n) for name in names}
    args: dict[str, object] = dict(
        dt=1.0,
        trace=trace,
        deviator=deviator,
        L=None,
        rotation=None,
        rate="gn",
        offsets=np.arange(cells + 1, dtype=np.int64) * points_per_cell,
        counts=np.full(cells, points_per_cell, dtype=np.int64),
        cell_activity=np.ones(cells),
        point_activity=None,
        mgp_diag=np.ones(n),
        J=np.ones(n),
        j_min=1e-8,
        kappa=np.full(n, 10.0),
        mu=np.full(n, 5.0),
        p_bound=np.full(n, -1.0),
        **history,
        excluded=None,
        A=np.ones(n),
        B=np.zeros(n),
        n=np.ones(n),
        C=np.zeros(n),
        cap=np.full(n, 10.0),
        epsdot0=np.ones(n),
        m=np.ones(n),
        use_rate=False,
        mat_idx=np.zeros(n, dtype=np.int32),
        damage=None,
        D_work=None,
        scratch_d=np.empty((19, n)),
        scratch_b=np.empty((3, n), dtype=bool),
        scratch_l=np.empty(3 * n, dtype=np.int64),
        work_totals=True,
    )
    return args, tuple(history.values())
