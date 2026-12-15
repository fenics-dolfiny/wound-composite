"""Known stretch rates, velocity corrections and work on unit cells."""

import io
from dataclasses import replace
from typing import TypedDict

import numpy as np
import numpy.typing as npt
import pytest
from _mesh_fixture import configuration, tensor_hex_vertices

from imppy.config import Config
from imppy.constitutive.energy import EnergyTransfers
from imppy.contact import kernels as contact
from imppy.fem.admissibility import CellAdmissibility
from imppy.fem.cells import CellActivity
from imppy.fem.fields import ArrayField
from imppy.fem.gauss_points import GpSvd
from imppy.fem.operators import CellBatch, build_geometry, deformation_gradient
from imppy.fem.quadrature import integration_rule
from imppy.regncontrol import kernels
from imppy.regncontrol.distortion import prepare_distortion_geometry
from imppy.regncontrol.distortion_control import (
    DistortionControlState,
    DistortionReferenceTables,
    apply_dc_impulse,
)

_F64 = npt.NDArray[np.float64]
_DT = 0.25
_TET = np.vstack([np.zeros(3), np.eye(3)])


class _Inputs(TypedDict):
    cfg: Config
    tables: DistortionReferenceTables
    state: DistortionControlState
    n_verts: int
    svd: GpSvd
    Minv_arr: _F64
    cells: CellActivity
    gp_counts: npt.NDArray[np.int64]
    mat_idx_gp: npt.NDArray[np.int32]
    u_h: ArrayField


@pytest.fixture(scope="module", params=["python", "native"])
def operator(request: pytest.FixtureRequest) -> kernels.RegnControlKernels:
    native = request.param == "native"
    bundle = kernels.cpp_kernels(1) if native else kernels.python_kernels()
    assert (bundle.prepare_impulse is not None) == native
    return bundle


def _state() -> DistortionControlState:
    return DistortionControlState.build(pgs_fail=[None], pgs_forensic=[None])


def _inputs(
    displacement: _F64,
    *,
    bodies: str = "both",
    rigid: bool = False,
    **options: bool,
) -> _Inputs:
    """Build disconnected unit cells with one unit of mass per vertex."""
    cfg = configuration(
        distortion=dict(dc_mode="impulse", dc_r=0.25, dc_r_act=0.5, dc_bodies=bodies, **options),
        scenario=dict(rigid_bullet=rigid),
    )
    count, width, _ = displacement.shape
    kind = "tetrahedron" if width == 4 else "hexahedron"
    reference = _TET if width == 4 else tensor_hex_vertices()
    vertices = np.arange(count * width, dtype=np.int64).reshape(count, width)
    coords = np.vstack([reference + np.array([2 * i, 0, 0]) for i in range(count)])
    geom = build_geometry(coords, [CellBatch(kind, vertices)], {kind: integration_rule(kind)})
    labels = np.arange(count, dtype=np.int32) % 2
    table = prepare_distortion_geometry(cfg, geom, labels).dc_tables
    assert table is not None
    u = displacement.reshape(-1, 3).T.ravel()
    left, values, right = np.linalg.svd(deformation_gradient(geom, u))
    return _Inputs(
        cfg=cfg,
        tables=table,
        state=_state(),
        n_verts=len(coords),
        svd=GpSvd([values], [left], [right]),
        Minv_arr=np.ones_like(u),
        cells=CellActivity(ArrayField(np.ones(count)), geom),
        gp_counts=geom.gp_counts,
        mat_idx_gp=labels[geom.gp2el],
        u_h=ArrayField(u),
    )


def _tets(*heights: float, bodies: str = "both", **options: bool) -> _Inputs:
    u = np.zeros((len(heights), 4, 3))
    u[:, 3, 2] = np.array(heights) - 1.0
    return _inputs(u, bodies=bodies, **options)


@pytest.mark.parametrize(
    ("height", "rate", "screened", "complete"),
    [
        (0.50, -1.5, None, -1.0),  # At activation only the full scan checks.
        (0.50 - 2.0**-53, -1.5, -1.0 + 2.0**-51, -1.0 + 2.0**-51),
        (0.375, np.nextafter(-0.5, 0.0), None, None),
        (0.375, -0.5, None, None),  # Land exactly on the floor.
        (0.375, np.nextafter(-0.5, -1.0), -0.5, -0.5),
        (0.375, 0.5, None, None),
        (0.25, 0.5, 0.0, 0.0),  # The row remains, but release is allowed.
        (0.125, -0.5, 0.0, 0.0),
    ],
)
def test_stretch_thresholds(
    operator: kernels.RegnControlKernels,
    height: float,
    rate: float,
    screened: float | None,
    complete: float | None,
) -> None:
    # On a unit tetrahedron, ds_z/dt = v_z(3) - v_z(0). Its centroid and
    # all four corners must give the same row. The minimum admissible
    # rate is (1/4 - height)/dt above the floor, zero at or below it.
    inputs = _tets(height)
    inputs["Minv_arr"][-1] = 2.0
    v = np.zeros(12)
    v[-1] = rate
    gradient = np.zeros((4, 3))
    gradient[[0, 3], 2] = [-1, 1]
    initial = v.copy()
    for check_all, target in ((False, screened), (True, complete)):
        inputs["state"] = _state()
        rows, owners, restore = operator.impulse_rows(v, _DT, check_all=check_all, **inputs)
        count = 0 if target is None else 5
        assert not restore and len(rows) == count
        np.testing.assert_array_equal(owners, np.zeros(count, dtype=int))
        assert inputs["state"].stats["n_rows_cor"] == (4 if count else 0)
        for nodes, grad, diagonal, limit in rows:
            np.testing.assert_array_equal(nodes, np.arange(4))
            # Mapped basis gradients can differ by roundoff at the unit
            # tetrahedron. Keep the activation and rate limit exact.
            np.testing.assert_allclose(grad, gradient, rtol=0, atol=2e-15)
            assert diagonal == pytest.approx(3.0, abs=2e-15)
            assert limit == target
        np.testing.assert_array_equal(v, initial)


def test_rotated_principal_rates(operator: kernels.RegnControlKernels) -> None:
    # A quarter turn maps Z to x and X to -z. Further compression in
    # Z must stop. The X stretch would fall from 3/8 to 1/8.
    deformed = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -0.375], [0.0, 1.0, 0.0], [0.125, 0.0, 0.0]])
    inputs = _inputs((deformed - _TET)[None])
    v = np.zeros(12)
    v[3], v[9] = -0.5, 1.0
    rows, owners, restore = operator.impulse_rows(v, _DT, **inputs)
    assert not restore and len(rows) == 10
    np.testing.assert_array_equal(owners, np.zeros(10, dtype=int))
    expected = np.zeros((2, 4, 3))
    expected[0, [0, 3], 0] = [-1.0, 1.0]
    expected[1, [0, 1], 2] = [1.0, -1.0]
    for i, (nodes, grad, diagonal, target) in enumerate(rows):
        np.testing.assert_array_equal(nodes, np.arange(4))
        np.testing.assert_allclose(grad, expected[i % 2], atol=2e-15, rtol=0.0)
        assert diagonal == pytest.approx(2.0, abs=2e-15)
        assert target == pytest.approx((0.0, -0.5)[i % 2], abs=2e-15)


@pytest.mark.parametrize(
    ("bodies", "rigid", "active", "missed"),
    [
        ("both", False, [0, 3], 3),
        ("plate", False, [0], 2),
        ("bullet", False, [3], 1),
        ("both", True, [0], 2),
    ],
)
def test_active_cells_and_stretch_history(
    operator: kernels.RegnControlKernels,
    bodies: str,
    rigid: bool,
    active: list[int],
    missed: int,
) -> None:
    # Body labels alternate. Cell 0 still exists. Cells 1 and 2 have
    # been deleted. Cell 4 is pinned so it can miss a threshold but
    # cannot contribute a correction.
    inputs = _tets(*([0.125] * 5), bodies=bodies, rigid=rigid)
    cells = inputs["cells"].array
    cells[:] = [0.5, 0.0, 0.0, 1.0, 1.0]
    inputs["Minv_arr"].reshape(3, -1)[:, 16:] = 0.0
    state = inputs["state"]
    state.point_stretch_prev[0] = np.full(5, 0.5)
    v = np.zeros(60)
    for count in (1, 2):
        rows, owners, restore = operator.impulse_rows(v, _DT, **inputs)
        assert not restore and len(rows) == 5 * len(active)
        np.testing.assert_array_equal(owners, active + [i for i in active for _ in range(4)])
        for owner, (nodes, _, diagonal, target) in zip(owners, rows, strict=True):
            np.testing.assert_array_equal(nodes, 4 * owner + np.arange(4))
            assert diagonal == pytest.approx(2.0, abs=2e-15)
            assert target == 0.0
        assert state.stats["miss"] == missed
        assert state.stats["n_rows_cor"] == 4 * count * len(active)
        assert state.stats["sigma3_min_run"] == state.stats["sigma3_min_cor"] == 0.125
        previous = state.point_stretch_prev[0]
        np.testing.assert_array_equal(previous, np.full(5, 0.125))
        assert not np.shares_memory(previous, inputs["svd"].S[0])
    np.testing.assert_array_equal(cells, [0.5, 0.0, 0.0, 1.0, 1.0])


def test_no_stretch_factors(operator: kernels.RegnControlKernels) -> None:
    inputs = _tets(0.125)
    inputs["svd"] = GpSvd([None], [None], [None])
    state = inputs["state"]
    rows, owners, restore = operator.impulse_rows(np.zeros(12), _DT, **inputs)
    assert len(rows) == len(owners) == 0 and not restore
    assert state.point_stretch_prev == [None]
    assert state.stats == DistortionControlState.initial_stats()


def test_point_only_screen(operator: kernels.RegnControlKernels) -> None:
    # Disable the corner check and move the origin as in the coupled
    # case below. Only the faster motion violates the point threshold.
    u = np.zeros((1, 8, 3))
    u[0, 0] = 0.375
    inputs = _inputs(u, dc_corner=False)
    for speed, count in ((0.0625, 0), (0.25, 1)):
        v = np.zeros(24)
        v[::8] = speed
        rows, owners, restore = operator.impulse_rows(v, _DT, **inputs)
        assert not restore and len(rows) == len(owners) == count
        assert inputs["state"].stats["n_rows_cor"] == 0
        if count:
            assert rows[0][3] < 0.0


@pytest.mark.parametrize(
    ("shift", "speed", "target"),
    [
        (0.1875, 0.375, -0.75),  # predictive
        (0.3125, 0.25, 0.0),  # compressed
        (0.375, 0.0625, 0.0),  # inverted
        (0.375, 0.25, 0.0),  # also predicts a Gauss-point crossing
        (0.3125, -0.25, 0.0),  # releasing
    ],
)
def test_corner_impulse_and_work(
    operator: kernels.RegnControlKernels, shift: float, speed: float, target: float
) -> None:
    # Move only the origin of a unit cube along (1,1,1). At this corner
    # F = I - shift * 11^T. The signed stretch is 1 - 3*shift and its
    # rate is -3*speed, including when the corner is inverted.
    u = np.zeros((1, 8, 3))
    u[0, 0] = shift
    inputs = _inputs(u)
    s = 1.0 - 3.0 * shift
    # At the nearest Gauss point the origin's gradient is (-b^2,)*3.
    b = (1.0 + 1.0 / np.sqrt(3.0)) / 2.0
    gp_stretch = 1.0 - 3.0 * shift * b**2
    assert gp_stretch > 0.25
    assert np.min(inputs["svd"].S[0]) == pytest.approx(gp_stretch, abs=2.0e-15)
    gp_target = (0.25 - gp_stretch) / _DT
    crossing = -3.0 * speed * b**2 < gp_target
    v = np.zeros(24)
    v[::8] = speed
    rows, owners, restore = operator.impulse_rows(v, _DT, **inputs)
    count = 2 if crossing else 1
    assert not restore and len(rows) == count
    np.testing.assert_array_equal(owners, [0] * count)
    state = inputs["state"]
    assert state.stats["n_rows_cor"] == 1
    assert state.stats["sigma3_min_run"] == 1.0
    assert state.stats["sigma3_min_cor"] == pytest.approx(s if s < 0.25 else 1.0, abs=2.0e-15)
    nodes, g, diagonal, limit = rows[-1]
    # The origin and the three adjacent vertices supply the gradient.
    gradient = np.zeros((8, 3))
    gradient[0] = -1.0
    gradient[[1, 2, 4]] = 1.0 / 3.0
    np.testing.assert_array_equal(nodes, np.arange(8))
    # The mapped gradient uses both singular vectors. Allow roundoff
    # in the nonzero components and twice the relative error in G G^T.
    eps = np.finfo(float).eps
    np.testing.assert_allclose(g, gradient, rtol=16 * eps, atol=4 * eps)
    assert diagonal == pytest.approx(4.0, rel=32 * eps, abs=0.0)
    assert diagonal == pytest.approx(float(np.sum(g * g)), rel=8 * eps, abs=0.0)
    assert limit == pytest.approx(target, abs=5.0e-15)
    # With unit masses, G M^-1 G^T = 4. A separating velocity needs
    # no impulse even though the constraint is present.
    lam = max(0.0, (target + 3.0 * speed) / 4.0)
    delta = lam * gradient.T.ravel()
    if crossing:
        # The point row comes first. The corner correction alone
        # makes it slack, so its optimal multiplier must be zero.
        gp_nodes, gp_grad, gp_diag, gp_limit = rows[0]
        np.testing.assert_array_equal(gp_nodes, np.arange(8))
        # The three components coincide. The derivative depends only
        # on how many coordinates of the vertex equal one.
        a = 1.0 - b
        p = (b * b - 2 * b * a) / 3
        q = (2 * b * a - a * a) / 3
        r = a * a
        expected = np.repeat(np.array([-(b**2), p, p, q, p, q, q, r])[:, None], 3, axis=1)
        np.testing.assert_allclose(gp_grad, expected, rtol=0.0, atol=2.0e-15)
        assert gp_diag == pytest.approx(4.0 / 3.0, abs=5.0e-15)
        assert gp_limit == pytest.approx(gp_target, abs=1.0e-14)
        assert expected.T.ravel() @ (v + delta) > gp_target
    initial = v.copy()
    inputs["state"] = _state()
    energy = EnergyTransfers()
    internal = np.arange(24, dtype=float)
    rhs = np.zeros_like(v)
    rhs[0] = 2.0
    apply_dc_impulse(
        v,
        _DT,
        internal,
        rhs,
        kernels=operator,
        mlump_arr=np.ones_like(v),
        monf=io.StringIO(),
        step=0,
        time=0.0,
        energy_transfers=energy,
        **inputs,
    )
    state = inputs["state"]
    assert state.pgs_fail == [None] and state.active_count == [count]
    assert state.stats["lam_max"] == pytest.approx(lam, abs=2.0e-14)
    np.testing.assert_allclose(v, initial + delta, rtol=0.0, atol=2.0e-14)
    impulse = (v - initial).reshape(3, -1).T
    np.testing.assert_allclose(impulse.sum(axis=0), 0.0, atol=2.0e-14)
    current = tensor_hex_vertices() + u[0]
    np.testing.assert_allclose(np.cross(current, impulse).sum(axis=0), 0.0, atol=2.0e-14)
    loss = 3.0 * speed * lam - 2.0 * lam**2
    assert energy.dc == pytest.approx(loss, abs=2.0e-14)
    np.testing.assert_allclose(
        state.pending_work_cross_terms[0],
        _DT * np.array([(internal + rhs) @ delta, internal @ delta, 1.0]),
        rtol=0.0,
        atol=2e-14,
    )


@pytest.mark.parametrize(
    ("native", "fast", "prefilter"),
    [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, False, True),
        (True, True, True),
    ],
)
def test_whole_cell_rebuild_and_retry(native: bool, fast: bool, prefilter: bool) -> None:
    """A second cell must enter the solve after the first screen."""
    op = kernels.cpp_kernels(1) if native else kernels.python_kernels()
    inputs = _tets(0.375, 0.75, 1.0, dc_cell=True, dc_fast_rows=fast, dc_scan_prefilter=prefilter)
    geom = inputs["cells"].geometry
    assert geom is not None
    guard = CellAdmissibility.from_connectivity(
        geom.reference_coordinates,
        geom.elverts[:, :4],
        contact.cpp_kernels(1) if native else contact.python_kernels(),
        0.01,
    )
    # Only the first cell starts below 1/2. The second would invert
    # without a whole-cell check. The third stays at rest.
    v = np.zeros(36)
    v.reshape(3, 3, 4)[2, :2, 3] = [-0.75, -4.0]
    initial = v.copy()
    energy = EnergyTransfers()

    def apply() -> None:
        apply_dc_impulse(
            v,
            _DT,
            kernels=op,
            cell_guard=guard,
            mlump_arr=np.ones_like(v),
            monf=io.StringIO(),
            step=0,
            time=0.0,
            energy_transfers=energy,
            **inputs,
        )

    # Exhaust the correction budget before solving the augmented set.
    cfg = inputs["cfg"]
    inputs["cfg"] = replace(cfg, solvers=replace(cfg.solvers, dc_cell_max_passes=1))
    failed = inputs["state"]
    previous = np.ones(3)
    failed.point_stretch_prev[0] = previous
    apply()
    assert failed.pgs_fail == ["DC: DC_CELL_NONCONVERGED"]
    assert failed.point_stretch_prev[0] is previous
    np.testing.assert_array_equal(previous, np.ones(3))
    assert failed.pending_work_cross_terms == [None] and energy.dc == 0.0
    np.testing.assert_array_equal(v, initial)

    # The caller discards the failed trial's counters before retry.
    inputs["cfg"] = cfg
    state = _state()
    inputs["state"] = state
    state.point_stretch_prev[0] = previous
    apply()
    assert state.pgs_fail == [None] and state.stats["cell_rows_max"] == 1
    assert state.stats["cell_passes_max"] == 2
    np.testing.assert_array_equal(state.point_stretch_prev[0], [0.375, 0.75, 1.0])
    # Cell 0 needs a relative rate increase of 1/4 to reach -1/2.
    # In cell 1 both Jdot >= 0 and the z rate >= -2 bind. The
    # matrix G M^-1 G^T = [[17/4,2],[2,2]] maps (8/9,1/9) to (4,2).
    expected = np.zeros((3, 3, 4))
    expected[2, 0] = [-0.125, 0.0, 0.0, -0.625]
    expected[:, 1] = [[-2 / 3, 2 / 3, 0.0, 0.0], [-2 / 3, 0.0, 2 / 3, 0.0], [-1.0, 0.0, 0.0, -3.0]]
    np.testing.assert_allclose(v, expected.ravel(), atol=2.0e-11, rtol=0.0)
    assert state.stats["lam_max"] == pytest.approx(8 / 9, abs=2.0e-11)
    assert energy.dc == pytest.approx(0.5 * (initial @ initial - np.sum(expected**2)), abs=5.0e-11)

    if fast:
        from unittest.mock import patch

        from imppy.regncontrol import distortion_control as dc

        # Losing the optional search cache must preserve the constrained
        # solution and charge its kinetic loss exactly once.
        inputs["state"] = _state()
        energy = EnergyTransfers()
        v[:] = initial
        with (
            patch.object(dc._ScanPrefilter, "build", side_effect=MemoryError) as scan,
            patch.object(dc, "_reuse_screened_corner_svd", side_effect=MemoryError) as reuse,
        ):
            apply()
        assert scan.called == prefilter and reuse.called
        assert inputs["state"].pgs_fail == [None]
        np.testing.assert_allclose(v, expected.ravel(), atol=2e-11, rtol=0.0)
        assert energy.dc == pytest.approx(
            0.5 * (initial @ initial - np.sum(expected**2)), abs=5e-11
        )


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("layout", "corner-screen layout"),
        ("omit", "omitted without exact"),
        ("matrix", "tensor exceeds"),
        ("infinite", "became nonfinite"),
        ("det", "determinant exceeds"),
    ],
)
def test_corner_screen_rejects_bad_native_results(
    fault: str, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from importlib import import_module

    ext = import_module(kernels._CPP_MODULE)
    original = ext.corner_candidates

    def corrupt(*args: object) -> object:
        elements, corners, tensors, determinants = original(*args)
        if fault == "layout":
            return elements.astype(float), corners, tensors, determinants
        if fault == "omit":
            return elements[:0], corners[:0], tensors[:0], determinants[:0]
        if len(elements):
            if fault == "det":
                determinants[0] += 1.0
            else:
                tensors[0, 0, 0] += np.inf if fault == "infinite" else 1.0
        return elements, corners, tensors, determinants

    monkeypatch.setattr(ext, "corner_candidates", corrupt)
    with pytest.raises(RuntimeError, match=reason):
        kernels._screen_self_test(ext)
