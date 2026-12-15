"""Objective increments against analytical and independent references."""

import math
import unittest
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from imppy.constitutive.increment import objective_increment
from imppy.constitutive.kernels import ConstitutiveKernels, cpp_kernels, python_kernels
from imppy.fem import kinematics as kin


def rotation(angle: float) -> npt.NDArray[np.float64]:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_trial_stress_under_rigid_spin(material_ops: ConstitutiveKernels) -> None:
    # Rotate the principal axes by 45 degrees. Partial activity must
    # preserve the effective stress of a surviving point.
    theta = math.pi / 4
    old = np.zeros((6, 3))
    old[:3] = [[2], [-1], [-1]]
    current = np.stack([rotation(0), rotation(theta), rotation(0)])
    spin = np.zeros_like(current)
    spin[1, 1, 0], spin[1, 0, 1] = theta, -theta
    args = (tuple(old), np.zeros_like(spin), np.ones(3), 1.0, [1.0, 0.25, 0.0])
    for rate in ("gn", "jaumann"):
        stress, equivalent = material_ops.trial_stress(*args, rate=rate, rotation=current, L=spin)
        np.testing.assert_array_equal(stress[:, 0], old[:, 0])
        np.testing.assert_allclose(stress[:, 1], [0.5, 0.5, -1, 1.5, 0, 0], atol=2e-15, rtol=0)
        np.testing.assert_array_equal(stress[:, 2], 0)
        np.testing.assert_allclose(equivalent, [3, 3, 0], atol=2e-15, rtol=0)
    with pytest.raises(ValueError, match="unknown objective stress rate"):
        material_ops.trial_stress(*args, rate="invalid")
    with pytest.raises(ValueError, match="velocity-gradient"):
        material_ops.trial_stress(*args, rate="jaumann")
    # Converting an input must still protect its original storage.
    for history in (old, old[:, ::-1], old.view(np.int64)):
        with pytest.raises(ValueError, match="must not overlap"):
            material_ops.trial_stress(tuple(history), *args[1:], rate="gn", out=old)
    with pytest.raises(ValueError, match="C-order"):
        material_ops.trial_stress(*args, rate="gn", out=np.empty_like(old)[:, ::-1])
    with pytest.raises(ValueError, match=r"invalid rotation|rotation: expected shape"):
        material_ops.trial_stress(*args, rate="gn", rotation=current[0])
    with pytest.raises(ValueError, match="must not overlap"):
        material_ops.rotation_increment(current, current, out=current)
    for history in (current[::-1], current.view(np.int64)):
        with pytest.raises(ValueError, match="must not overlap"):
            material_ops.rotation_increment(current.copy(), history, out=current)
    with pytest.raises(ValueError, match="C-order"):
        material_ops.rotation_increment(current, current, out=np.empty_like(current).T)
    with pytest.raises(ValueError, match=r"matching|r_old: expected shape"):
        material_ops.rotation_increment(current, current[0])


def test_stress_transport_with_shear(material_ops: ConstitutiveKernels) -> None:
    # Prescribe the same rotation for both trials. The deviator (2,-2,0)
    # turns through twice the angle in its xx and xy components. The xz
    # elastic increment is applied in the current frame after transport.
    angles = np.array([-math.pi / 4, 2.0**-14])
    old = material_ops.deviatoric(np.array([np.diag([4, 0, 2]), np.diag([-3, -7, -5])], float))
    np.testing.assert_array_equal(old, np.tile(np.diag([2, -2, 0]), (2, 1, 1)))
    dt = 0.25
    mu = np.array([2.0, 4.0])
    dev = np.zeros_like(old)
    dev[:, 0, 2] = dev[:, 2, 0] = [1.5, -0.5]
    L = dev.copy()
    L[:, 1, 0], L[:, 0, 1] = angles / dt, -angles / dt
    rotations = np.stack([rotation(angle) for angle in angles])
    expected = np.zeros_like(old)
    expected[:, 0, 0] = 2 * np.cos(2 * angles)
    expected[:, 1, 1] = -expected[:, 0, 0]
    expected[:, 0, 1] = expected[:, 1, 0] = 2 * np.sin(2 * angles)
    expected[:, 0, 2] = expected[:, 2, 0] = [1.5, -1.0]
    for trial in (
        material_ops.trial_gn(rotations, old, dev, mu, dt),
        material_ops.trial_jaumann(L, old, dev, mu, dt),
    ):
        np.testing.assert_allclose(trial, expected, rtol=2e-15, atol=2e-15)


def test_affine_velocity_in_current_coordinates() -> None:
    # Unit tetrahedron stretched by 2 along x, then sheared in y.
    grad = np.array([[[-1.0, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]])
    u = np.zeros(12)
    u[1] = 1.0
    v = np.zeros_like(u)
    v[5] = 6.0
    vertices = np.arange(4)[None, :]
    support = (4, vertices, [0], grad)
    F, inverse = kin.gp_deformation(u, *support, 1e-10)
    np.testing.assert_array_equal(F[0], np.diag([2, 1, 1]))
    np.testing.assert_array_equal(inverse[0], np.diag([0.5, 1, 1]))
    L, trace, D = kin.gp_rates(v, *support, inverse, need_velocity_gradient=True)
    assert L is not None
    np.testing.assert_array_equal(L[0], [[0, 0, 0], [3, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(trace, [0])
    np.testing.assert_array_equal(D, 0.5 * (L + L.transpose(0, 2, 1)))
    for offsets, error in (([0.0, 1.0], IndexError), ([0, 2], ValueError)):
        with pytest.raises(error, match="offsets"):
            kin.gp_prepared(u, v, *support, offsets, 1e-10, need_velocity_gradient=False)
    with pytest.raises(IndexError, match="integer"):
        kin.gp_gradients(v, 4, vertices, [False], grad)
    with pytest.raises(ValueError, match="range"):
        kin.gp_gradients(v, 4, vertices - 1, [0], grad)


@pytest.mark.parametrize("padding", [0, 4])
def test_affine_motion_on_interleaved_tetrahedra(
    material_ops: ConstitutiveKernels, padding: int
) -> None:
    # Unit tetrahedra with interleaved vertices and unequal point counts.
    X = np.column_stack((np.zeros(3), np.eye(3)))
    vertices = np.pad(np.arange(8).reshape(4, 2).T, ((0, 0), (0, padding)))
    point = np.array([0, 1, 1])
    grad = np.zeros((3, 4 + padding, 3))
    grad[:, :4] = np.vstack((-np.ones(3), np.eye(3)))
    support = (8, vertices, point, grad)

    # Prescribe v in current coordinates. The second motion is pure spin.
    F = np.array([[[2, 1, 0], [0, 1, 1], [0, 0, 1]], [[1, 0, 0], [-1, 1, 0], [0, 1, 0.5]]])
    L = np.array([[[2, -1, 3], [3, 1, 1], [-1, -1, 0]], [[0, 0, 1], [0, 0, -2], [-1, 2, 0]]])
    x = F @ X + 3
    u = (x - X).transpose(1, 2, 0).ravel()
    v = (L @ x - 5).transpose(1, 2, 0).ravel()
    F, L = F[point], L[point]
    J = np.array([2, 0.5, 0.5])
    inverse = np.array(
        [[[0.5, -0.5, 0.5], [0, 1, -1], [0, 0, 1]], [[1, 0, 0], [1, 1, 0], [-2, -2, 2]]]
    )[point]
    D = (L + L.transpose(0, 2, 1)) / 2
    trace = np.array([3, 0, 0])
    dev = D - (trace[:, None, None] / 3) * np.eye(3)

    np.testing.assert_array_equal(material_ops.gp_gradients(v, *support), L @ F)
    np.testing.assert_array_equal(material_ops.gp_deformation(u, *support, 0.25), (F, inverse))
    velocity, strain, volume, shear = material_ops.spatial_rates(L @ F, inverse)
    np.testing.assert_array_equal(velocity, L)
    np.testing.assert_array_equal(strain, D)
    np.testing.assert_array_equal(volume, trace)
    np.testing.assert_array_equal(shear, dev)
    for keep, diagonal in ((False, True), (True, False)):
        rates = material_ops.gp_rates(v, *support, inverse, need_velocity_gradient=keep)
        prepared = material_ops.gp_prepared(
            u,
            v,
            *support,
            [0, 1, 3],
            0.25,
            need_velocity_gradient=keep,
            need_force_diagonal=diagonal,
        )
        np.testing.assert_array_equal(prepared[:2], (F, inverse))
        np.testing.assert_array_equal(prepared[5], J[:, None, None] * inverse.transpose(0, 2, 1))
        np.testing.assert_array_equal(prepared[6], J)
        if diagonal:
            np.testing.assert_array_equal(prepared[7], L.diagonal(axis1=1, axis2=2))
        else:
            assert prepared[7] is None
        for gradient, tr, deviator in (rates, prepared[2:5]):
            if keep:
                np.testing.assert_array_equal(gradient, L)
            else:
                assert gradient is None
            np.testing.assert_array_equal(tr, trace)
            np.testing.assert_array_equal(deviator, dev)


def test_signed_inverse_floor_at_collapse(material_ops: ConstitutiveKernels) -> None:
    # Quarter turn followed by axial compression through zero.
    stretch = np.array([-1, -0.125, 0, 0.125, 1])
    F = np.tile([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]], (5, 1, 1))
    F[:, 2, 2] = stretch
    actual, J, inverse = material_ops.deformation(F - np.eye(3), 0.25)
    np.testing.assert_array_equal(actual, F)
    np.testing.assert_array_equal(J, stretch)
    np.testing.assert_allclose(material_ops.det3_lu(F), stretch, rtol=1e-15, atol=0)
    expected = np.zeros_like(F)
    expected[:, 0, 1] = [1, 0.5, 0, 0.5, 1]
    expected[:, 1, 0] = -expected[:, 0, 1]
    expected[:, 2, 2] = [-1, -4, 4, 4, 1]
    np.testing.assert_array_equal(inverse, expected)


def test_prepared_offsets_must_match_point_ownership(material_ops: ConstitutiveKernels) -> None:
    u = np.zeros(12)
    vertices = np.tile(np.arange(4), (2, 1))
    grad = np.tile(np.vstack((-np.ones(3), np.eye(3))), (3, 1, 1))
    for offsets, error in (
        ([0, 1, 2], "offsets"),
        ([0, 4, 3], "invalid element offsets"),
        ([0, 2, 3], "element-contiguous"),
    ):
        with pytest.raises(ValueError, match=error):
            material_ops.gp_prepared(
                u, u, 4, vertices, [0, 1, 1], grad, offsets, 0.25, need_velocity_gradient=False
            )


class MaterialIncrementTests(unittest.TestCase):
    native: ConstitutiveKernels

    @classmethod
    def setUpClass(cls) -> None:
        cls.native = cpp_kernels(1)

    def call(
        self,
        current: npt.NDArray[np.float64],
        previous: npt.NDArray[np.float64] | None = None,
        *,
        enabled: npt.NDArray[np.bool_] | None = None,
        weights: npt.NDArray[np.float64] | None = None,
        counts: npt.NDArray[np.int64] | None = None,
        rate: str = "gn",
        transport: npt.NDArray[np.float64] | None = None,
        threads: int = 1,
    ) -> Any:
        n = len(current)
        counts = np.ones(n, dtype=np.int64) if counts is None else counts
        offsets = np.r_[0, np.cumsum(counts, dtype=np.int64)]
        enabled = np.ones(n, dtype=bool) if enabled is None else enabled
        weights = np.ones(n) if weights is None else weights
        return cpp_kernels(threads).material_increment(  # type: ignore[misc]
            current, previous, weights, offsets, counts, enabled, rate, transport
        )

    def test_exact_rotation_and_stretch(self) -> None:
        strain = np.array([0.14, -0.08, 0.03])
        R = rotation(0.71)
        F = np.broadcast_to(R @ np.diag(np.exp(strain)), (8, 3, 3)).copy()
        cell, dev, transport = self.call(F, counts=np.array([8]))
        expected = R @ np.diag(strain - strain.mean()) @ R.T
        np.testing.assert_allclose(cell, strain.sum(), atol=2e-15, rtol=2e-13)
        np.testing.assert_allclose(
            dev, np.broadcast_to(expected, dev.shape), atol=2e-15, rtol=2e-13
        )
        np.testing.assert_allclose(
            transport, np.broadcast_to(R, transport.shape), atol=2e-15, rtol=2e-13
        )
        for rate in ("gn", "jaumann"):
            cell, dev, transport = self.call(np.broadcast_to(R, (8, 3, 3)).copy(), rate=rate)
            np.testing.assert_allclose(cell, 0.0, atol=2e-15)
            np.testing.assert_allclose(dev, 0.0, atol=2e-15)
            np.testing.assert_allclose(transport, np.broadcast_to(R, transport.shape), atol=2e-15)

    def test_reference_and_threads(self) -> None:
        rng = np.random.default_rng(128)
        reference = python_kernels()
        for n in (0, 1, 8, 4097):
            old = np.eye(3) + 0.05 * rng.normal(size=(n, 3, 3))
            new = np.eye(3) + 0.09 * rng.normal(size=(n, 3, 3))
            counts = np.array([n], dtype=np.int64) if n else np.empty(0, dtype=np.int64)
            offsets = np.r_[0, np.cumsum(counts)]
            weights = rng.uniform(0.1, 2.0, n)
            for rate in ("gn", "jaumann"):
                result = objective_increment(
                    reference,
                    new,
                    old,
                    3e-8,
                    weights,
                    offsets,
                    counts,
                    np.ones(n, dtype=bool),
                    rate=rate,
                )
                for threads in (1, 4):
                    cell, dev, transport = self.call(
                        new, old, counts=counts, weights=weights, rate=rate, threads=threads
                    )
                    np.testing.assert_allclose(dev, result.deviator * 3e-8, atol=8e-15, rtol=3e-12)
                    np.testing.assert_allclose(transport, result.rotation, atol=8e-15, rtol=3e-12)
                    np.testing.assert_allclose(
                        np.repeat(cell, counts), result.trace * 3e-8, atol=2e-15, rtol=3e-12
                    )

    def test_independent_observer_rotations(self) -> None:
        old = np.diag([1.1, 0.9, 1.03])[None]
        new = (rotation(0.18) @ np.array([[1.2, 0.17, 0.0], [0.0, 0.95, 0.04], [0.0, 0.0, 0.98]]))[
            None
        ]
        observer0, observer1 = rotation(-0.42), rotation(0.61)
        for rate in ("gn", "jaumann"):
            transport = rotation(0.18)[None] if rate == "gn" else None
            transformed = observer1 @ transport @ observer0.T if transport is not None else None
            cell, dev, rot = self.call(new, old, rate=rate, transport=transport)
            cell2, dev2, rot2 = self.call(
                observer1 @ new, observer0 @ old, rate=rate, transport=transformed
            )
            np.testing.assert_allclose(cell2, cell, atol=2e-15, rtol=2e-13)
            np.testing.assert_allclose(dev2, observer1 @ dev @ observer1.T, atol=3e-15, rtol=3e-12)
            np.testing.assert_allclose(rot2, observer1 @ rot @ observer0.T, atol=3e-15, rtol=3e-12)

    def test_invalid_and_staged_geometry(self) -> None:
        F = np.broadcast_to(np.eye(3), (2, 3, 3)).copy()
        for bad in (np.nan, np.inf, -1.0, 0.0):
            F[1, 0, 0] = bad
            with self.assertRaises((ValueError, FloatingPointError)):
                self.call(F)
            cell, dev, transport = self.call(F, enabled=np.array([True, False]))
            np.testing.assert_array_equal(cell, 0.0)
            np.testing.assert_array_equal(dev, 0.0)
            np.testing.assert_array_equal(transport, np.broadcast_to(np.eye(3), transport.shape))
        with self.assertRaisesRegex(ValueError, "uniform within a cell"):
            self.call(F, enabled=np.array([True, False]), counts=np.array([2]))
        F[1] = np.eye(3)
        for weights in (np.zeros(2), np.array([-1.0, 2.0]), np.array([1.0, np.nan])):
            with self.assertRaises((ValueError, FloatingPointError)):
                self.call(F, weights=weights, counts=np.array([2]))


class WorkReductionTests(unittest.TestCase):
    def test_large_runtime_both_reduction_routes(self) -> None:
        import io
        from contextlib import redirect_stdout
        from dataclasses import replace

        from _material_fixture import material_cells
        from _mesh_fixture import configuration

        from imppy.fem.fields import as_array
        from imppy.fem.material import MaterialStateAdapter

        # Disconnected cubes with the same prescribed affine loading. This
        # checks the complete material owner, not a mirrored reduction
        # formula.
        ncells = 512
        x, geometry = material_cells(ncells)
        for threads in (1, 4):
            cfg = configuration(kernels=dict(use_cpp=True), output=dict(threads=threads))
            kernels = cpp_kernels(threads)
            calls = []

            def observed(*args: Any, **kwargs: Any) -> Any:
                calls.append(kwargs["work_totals"])
                return kernels.hypo_step(*args, **kwargs)  # type: ignore[misc]

            def build(bundle: ConstitutiveKernels) -> MaterialStateAdapter:
                bodies = np.zeros(ncells, dtype=np.int32)
                return MaterialStateAdapter.build(cfg, geometry, bodies, kernels=bundle)

            with redirect_stdout(io.StringIO()):
                reference = build(replace(kernels, hypo_step=None))
                owner = build(replace(kernels, hypo_step=observed))
                custom = build(replace(kernels, material_increment=None))
                for step in range(3):
                    displacement = np.zeros_like(x)
                    displacement[:, 0] = 0.01 * (step + 1) * x[:, 0]
                    displacement[:, 1] = 0.004 * (step + 1) * x[:, 0]
                    for material in (reference, owner, custom):
                        as_array(material.runtime.displacement.vec)[:] = displacement.T.ravel()
                        as_array(material.runtime.velocity.vec)[:] = (
                            displacement / (step + 1) / 1e-6
                        ).T.ravel()
                        material.advance(1e-6)
                        material.accept(step=step, time=step * 1e-6)
            self.assertEqual(calls, [threads > 1])
            np.testing.assert_array_equal(custom.cauchy_stress(), reference.cauchy_stress())
            np.testing.assert_allclose(
                owner.cauchy_stress(),
                reference.cauchy_stress(),
                rtol=3e-12,
                atol=512 * np.finfo(float).eps * cfg.properties.plate.kappa,
            )
            np.testing.assert_allclose(
                as_array(owner.history.eqp.vec),
                as_array(reference.history.eqp.vec),
                rtol=3e-12,
                atol=3e-14,
            )
            self.assertAlmostEqual(
                owner.runtime.energy_transfers.plastic,
                reference.runtime.energy_transfers.plastic,
                delta=3e-12 * max(1.0, abs(reference.runtime.energy_transfers.plastic)),
            )

    def update(
        self,
        n: int,
        threads: int,
        reduced: bool,
        *,
        invalid: float | None = None,
        direct: bool = False,
    ) -> tuple[Any, tuple[npt.NDArray[np.float64], ...], npt.NDArray[np.int32]]:
        from _material_fixture import hypo_inputs

        step = cpp_kernels(threads).hypo_step
        if step is None:
            self.fail("missing native hypo step")
        body = (np.arange(n) % 2).astype(np.int32)
        damage = np.zeros(n)
        if invalid is not None:
            damage[0] = invalid
        args, history = hypo_inputs(
            n, shear=np.linspace(0.15, 0.3, n), trace=None if direct else np.zeros(n)
        )
        history[2].fill(0.05)
        args.update(
            rotation=np.broadcast_to(np.eye(3), (n, 3, 3)).copy(),
            mgp_diag=np.geomspace(1e-12, 1e12, n),
            p_bound=np.full(n, -100.0),
            B=np.full(n, 2.0),
            n=np.full(n, 0.4),
            mat_idx=body,
            D_work=damage,
            cell_increment=np.zeros(n) if direct else None,
            work_totals=reduced,
        )
        result = step(**args)
        self.assertEqual(result[0], 0, result[1])
        return result, history, body

    def test_compensated_totals_and_unchanged_point_work(self) -> None:
        for n in (0, 1, 32, 4096):
            for threads in (1, 4):
                legacy, histories, body = self.update(n, threads, False)
                reduced, new_histories, _ = self.update(n, threads, True, direct=True)
                for a, b in zip(histories, new_histories):
                    np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(legacy[5], reduced[5])
                np.testing.assert_array_equal(legacy[6], reduced[6])
                total, plate, bullet = reduced[7]
                self.assertIsNone(reduced[8])
                for value, reference in (
                    (total, math.fsum(legacy[6])),
                    (plate, math.fsum(legacy[6][body == 0])),
                    (bullet, math.fsum(legacy[6][body != 0])),
                ):
                    self.assertAlmostEqual(value, reference, delta=3e-15 * max(1.0, abs(reference)))
                self.assertEqual(total, plate + bullet)

    def test_nonfinite_work_is_not_hidden(self) -> None:
        for threads in (1, 4):
            for invalid in (np.nan, np.inf, -np.inf):
                result, _, _ = self.update(4096, threads, True, invalid=invalid)
                self.assertFalse(np.isfinite(result[6][0]))
                self.assertFalse(np.isfinite(result[7][0]))
                self.assertFalse(np.isfinite(result[7][1]))
