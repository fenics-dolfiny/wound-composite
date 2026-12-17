"""Finite-strain plastic return, elastic energy and workspace ownership."""

import io
import unittest
from contextlib import redirect_stdout
from dataclasses import fields, replace
from typing import Any
from unittest.mock import patch

import numpy as np
from _material_fixture import material_cells, multiplicative_inputs

from imppy.constitutive import multiplicative as mult
from imppy.constitutive.kernels import ConstitutiveKernels, cpp_kernels
from imppy.constitutive.multiplicative import MultiplicativeStep


def inputs(n: int, *, tensors: bool = False, release: bool = False) -> dict[str, Any]:
    data = multiplicative_inputs(n, tensors=tensors, release=release)
    data["F"][:, 0, 0] = 1.05
    data["F"][:, 0, 1] = 0.04
    data.update(theta_star=np.full(n, 0.2), J_th_bar=np.full(n, 1.02))
    return data


def test_axisymmetric_ray(material_ops: ConstitutiveKernels) -> None:
    # q J / mu = |exp(2x) - exp(-x)| with x = log(4) - h.
    # Squaring stress would overflow or underflow at these moduli.
    a = np.log(4.0)
    normal = np.array([[1.0, -0.5, -0.5], [-0.5, 1.0, -0.5]])
    strain = a * normal
    mu, J = np.array([2.0**600, 2.0**-600]), np.array([0.5, 2.0])
    h = a * np.array([0.5, 1.5])
    squares, mean, s, q_tau = material_ops.mult_principal_stress(strain - h[:, None] * normal, mu)
    np.testing.assert_allclose(squares, [[4, 0.5, 0.5], [2, 0.25, 2]], rtol=2e-14)
    np.testing.assert_allclose(mean, [5 / 3, 17 / 12], rtol=2e-14)
    np.testing.assert_allclose(s / mu[:, None], normal * [[7 / 3], [-7 / 6]], rtol=2e-14)
    np.testing.assert_allclose(q_tau / mu, [3.5, 1.75], rtol=2e-14)

    q = material_ops.mult_q_of(h, strain, normal, mu, J)
    slope = material_ops.mult_dq_of(h, strain, normal, mu, J)
    np.testing.assert_allclose(q * J / mu, [3.5, 1.75], rtol=2e-14)
    np.testing.assert_allclose(slope * J / mu, [-8.5, 2.5], rtol=2e-14)

    # Two doublings reach the minimum only for the first point.
    minimum, ok = material_ops.mult_ray_minimiser(strain, normal, mu, J, a / np.array([5.0, 10.0]))
    np.testing.assert_array_equal(ok, [True, False])
    np.testing.assert_allclose(minimum, [a, 0.0], rtol=1e-13)


def test_pressure_and_energy_at_compression_floor(material_ops: ConstitutiveKernels) -> None:
    # At J = 1/2, freeze the slope of U/K = log(J)^2 / 2. The last
    # modulus makes K log(4) overflow although p and U are finite.
    J = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
    bulk = np.array([8.0, 2.0, 1.0, 4.0, 0.875 * np.finfo(float).max])
    p, U, below = material_ops.mult_volumetric(bulk, J, 0.5)
    log2 = np.log(2.0)
    base = 0.5 * log2**2
    np.testing.assert_array_equal(below, [True, False, False, False, False])
    np.testing.assert_allclose(p / bulk, [-2 * log2, -2 * log2, 0, log2 / 2, log2 / 2], rtol=2e-15)
    np.testing.assert_allclose(U / bulk, [base + log2 / 2, base, 0, base, 4 * base], rtol=2e-15)


def test_signed_elastic_release() -> None:
    # Stretches exp(a), exp(-a), 1 give potential 2 mu sinh(a)^2.
    # Resolve tiny strain, the smallest increase at 0.25 and large mu.
    a = np.array([2.0**-30, 0.25, 0.25])
    b = np.array([a[0] / 2, np.nextafter(0.25, 1.0), 0.125])
    mu = np.array([8e10, 8e10, np.finfo(float).max])
    old, new = (v[:, None] * [1, -1, 0] for v in (a, b))
    _, old_mean, _, _ = mult.principal_stress(old, mu)
    squares, new_mean, _, _ = mult.principal_stress(new, mu)
    release = mult._elastic_release(old, new, mu, old_mean, new_mean, squares)
    expected = mu * (2 * np.sinh(a - b) * np.sinh(a + b))
    np.testing.assert_allclose(release, expected, rtol=2e-14)


def test_mixed_plastic_returns(material_ops: ConstitutiveKernels) -> None:
    # The first point returns at log(2), the second exhausts four rays,
    # and the last reaches its rate-dependent yield on a second ray.
    data = inputs(3, tensors=True, release=True)
    data.update(theta_star=None, J_th_bar=None, J_vol=None)
    trial = np.array([[np.log(4), -np.log(2), -np.log(2)], [1, 0, -1], [0.5, 0, -0.5]])
    data["F"][:] = np.eye(3) * np.exp(trial)[:, None, :]
    jc, mu = data["jc"], data["mu"]
    jc.B.fill(0)
    jc.C[:2] = 0
    jc.A[:] = mu * [3.5, 1e-8, 0.05]
    step = material_ops.multiplicative_update(**data)

    np.testing.assert_array_equal(step.bad, [False, True, False])
    np.testing.assert_array_equal(step.idx_pl, [0, 2])
    assert step.n_substep == 1
    np.testing.assert_array_equal(step.cpinv[1], np.eye(3))
    assert step.eqp[1] == 0.1 and step.w_ref[1] == step.p[1] == 0.0
    np.testing.assert_array_equal(step.s_dev[:, 1], 0.0)

    idx = step.idx_pl
    np.testing.assert_allclose(step.dep_pl[0], np.log(2), rtol=1e-10)
    np.testing.assert_allclose(step.cpinv[0], np.diag([0.25, 2, 2]), rtol=2e-10)
    np.testing.assert_allclose(np.linalg.det(step.cpinv), 1.0, rtol=2e-14)
    np.testing.assert_allclose(step.eqp[idx], 0.1 + step.dep_pl, rtol=2e-14)
    log_rate = np.log(step.dep_pl / data["dt"])
    yield_stress = jc.A[idx] * (1 + jc.C[idx] * log_rate)
    np.testing.assert_allclose(step.q_pl, yield_stress, rtol=1e-10)
    # L L^T = Cp^-1, so F L gives the same elastic left stretch.
    elastic = data["F"][idx] @ np.linalg.cholesky(step.cpinv[idx])
    stress, _ = mult.neo_hookean_stress(elastic, mu[idx], data["kappa"][idx], data["j_comp_min"])
    np.testing.assert_allclose(step.s_dev[:, idx] / mu[idx], stress / mu[idx], rtol=0, atol=2e-14)
    assert step.e_log is not None and step.dep6_pl is not None and step.release_pl is not None
    np.testing.assert_allclose(
        step.e_log[:3, idx] + step.dep6_pl[:3], trial[idx].T, atol=2e-14, rtol=0
    )
    trial_energy = 0.5 * mu[idx] * (np.exp(2 * trial[idx]).sum(axis=1) - 3)
    np.testing.assert_allclose(step.release_pl + step.w_dev[idx], trial_energy, rtol=2e-14)


class MultiplicativeWorkspaceTests(unittest.TestCase):
    def assert_result(self, actual: MultiplicativeStep, expected: MultiplicativeStep) -> None:
        for field in fields(expected):
            a, b = getattr(actual, field.name), getattr(expected, field.name)
            if isinstance(b, np.ndarray):
                self.assertIsInstance(a, np.ndarray, field.name)
                self.assertEqual(a.shape, b.shape, field.name)
                self.assertEqual(a.dtype, b.dtype, field.name)
            if isinstance(b, np.ndarray) and b.dtype.kind == "f":
                finite = np.abs(b[np.isfinite(b)])
                scale = max(1.0, float(np.max(finite)) if finite.size else 0.0)
                np.testing.assert_allclose(
                    a,
                    b,
                    rtol=3e-13,
                    atol=64 * np.finfo(float).eps * scale,
                    equal_nan=True,
                    err_msg=field.name,
                )
            elif isinstance(b, np.ndarray):
                np.testing.assert_array_equal(a, b, err_msg=field.name)
            else:
                self.assertEqual(a, b, field.name)

    def test_all_outputs_and_threads(self) -> None:
        for threads in (1, 4):
            kernels = cpp_kernels(threads)
            for n in (0, 1, 17, 2048):
                for tensors, release in (
                    (False, False),
                    (False, True),
                    (True, False),
                    (True, True),
                ):
                    arguments = inputs(n, tensors=tensors, release=release)
                    workspace = kernels.multiplicative_workspace(  # type: ignore[misc]
                        n, want_tensors=tensors, want_release=release
                    )
                    expected = kernels.multiplicative_update(**arguments)
                    actual = kernels.multiplicative_update(**arguments, _workspace=workspace)
                    self.assert_result(actual, expected)
                    # The same arena handles elastic, invalid and
                    # disallowed points without inheriting evidence from
                    # its preceding call.
                    arguments["F"][:] = np.eye(3)
                    if n > 1:
                        arguments["F"][0, 0, 0] = np.nan
                        arguments["allow"][-1] = False
                    arguments["use_rate"] = False
                    self.assert_result(
                        kernels.multiplicative_update(**arguments, _workspace=workspace),
                        kernels.multiplicative_update(**arguments),
                    )

    def test_retained_arrays_survive_reuse(self) -> None:
        kernels = cpp_kernels(1)
        arguments = inputs(8, tensors=True, release=True)
        workspace = kernels.multiplicative_workspace(8, want_tensors=True, want_release=True)  # type: ignore[misc]
        first = kernels.multiplicative_update(**arguments, _workspace=workspace)
        retained = {
            name: (getattr(first, name), getattr(first, name).copy())
            for name in ("cpinv", "w_ref", "w_dev", "u_plus", "u_minus")
        }
        for value, _ in retained.values():
            self.assertFalse(
                any(
                    np.shares_memory(value, scratch) for scratch in workspace if scratch is not None
                )
            )
        self.assertTrue(np.shares_memory(first.s_dev, workspace[0]))
        arguments["cpinv"] = first.cpinv
        arguments["eqp"] = first.eqp.copy()  # accepted history is separate from borrowed trial EQP
        arguments["F"][:, 0, 0] = 1.09
        second = kernels.multiplicative_update(**arguments, _workspace=workspace)
        self.assertTrue(np.shares_memory(second.s_dev, first.s_dev))
        for name, (value, saved) in retained.items():
            np.testing.assert_array_equal(value, saved, err_msg=name)
            self.assertFalse(np.shares_memory(value, getattr(second, name)))

    def test_scratch_validation_and_input_aliases(self) -> None:
        kernels = cpp_kernels(1)
        arguments = inputs(8)

        def fresh() -> Any:
            result = kernels.multiplicative_workspace(8, want_release=False)  # type: ignore[misc]
            result[0].fill(42.0)
            result[1].fill(False)
            return result

        malformed = [
            fresh()[:3],
            (np.empty((11, 8)), *fresh()[1:]),
            (np.empty((12, 8), dtype=np.float32), *fresh()[1:]),
            (np.empty((8, 12)).T, *fresh()[1:]),
        ]
        readonly = fresh()
        readonly[0].flags.writeable = False
        malformed.append(readonly)
        misaligned = np.ndarray(
            (12, 8), dtype=float, buffer=np.empty(12 * 8 * 8 + 1, dtype=np.uint8), offset=1
        )
        malformed.append((misaligned, *fresh()[1:]))
        for workspace in malformed:
            with self.assertRaises((ValueError, TypeError)):
                kernels.multiplicative_update(**arguments, _workspace=workspace)
        workspace = fresh()
        overlapping = (workspace[0], workspace[0].ravel().view(bool)[:24].reshape(3, 8), None, None)
        with self.assertRaisesRegex(ValueError, "scratch arrays overlap"):
            kernels.multiplicative_update(**arguments, _workspace=overlapping)
        for key in ("eqp", "mu", "allow"):
            for strided in (False, True):
                workspace = fresh()
                payload = inputs(8)
                if key == "allow":
                    value = workspace[1][0]
                else:
                    workspace[0][0].fill(0.1 if key == "eqp" else 8e10)
                    value = workspace[0][0]
                payload[key] = value[::-1] if strided else value
                before = [x.copy() for x in workspace if x is not None]
                with self.assertRaisesRegex(ValueError, "overlaps an input"):
                    kernels.multiplicative_update(**payload, _workspace=workspace)
                for actual, expected in zip((x for x in workspace if x is not None), before):
                    np.testing.assert_array_equal(actual, expected)
        workspace = fresh()
        arguments["mu"] = workspace[0][0].view(
            np.int64
        )  # forcecast must not hide an original alias
        with self.assertRaisesRegex(ValueError, "overlaps an input"):
            kernels.multiplicative_update(**arguments, _workspace=workspace)

    def test_runtime_state_and_rollback(self) -> None:
        from _mesh_fixture import configuration

        from imppy.fem.fields import as_array
        from imppy.fem.material import MaterialStateAdapter

        x, geometry = material_cells()
        kernels = cpp_kernels(1)
        cfg = configuration(
            kernels=dict(use_cpp=True),
            model=dict(constitutive_model="hyper"),
            debug=dict(store_strain_tensors=True, kink_diagnostic=True),
        )
        with redirect_stdout(io.StringIO()):
            owner = MaterialStateAdapter.build(
                cfg, geometry, np.array([0], dtype=np.int32), kernels=kernels
            )
            reference = MaterialStateAdapter.build(
                cfg,
                geometry,
                np.array([0], dtype=np.int32),
                kernels=replace(kernels, multiplicative_workspace=None),
            )
            for step in range(2):
                for material in (owner, reference):
                    displacement = np.zeros_like(x)
                    displacement[:, 0] = 0.02 * (step + 1) * x[:, 0]
                    displacement[:, 1] = 0.004 * (step + 1) * x[:, 0]
                    as_array(material.runtime.displacement.vec)[:] = displacement.T.ravel()
                    material.advance(1e-6)
                    material.accept(step=step, time=step * 1e-6)
                np.testing.assert_allclose(
                    owner.cauchy_stress(), reference.cauchy_stress(), rtol=3e-13, atol=1e-5
                )
            runtime = owner.runtime
            if runtime.memory.cache is None:
                self.fail("native advance did not allocate a workspace cache")
            key = next(
                k for k in runtime.memory.cache if isinstance(k, tuple) and k[0] == "multiplicative"
            )
            workspace = runtime.memory.cache[key]
            state = owner.snapshot()
            retained = [
                (getattr(runtime.memory, name)[0], getattr(runtime.memory, name)[0].copy())
                for name in ("cpinv", "w_ref", "w_dev", "u_plus", "u_minus")
            ]
            target = np.zeros_like(x)
            target[:, 0] = 0.07 * x[:, 0]
            target[:, 1] = 0.014 * x[:, 0]
            target = target.T.ravel()
            as_array(runtime.displacement.vec)[:] = target
            owner.advance(1e-6)
            self.assertIs(workspace, runtime.memory.cache[key])
            for value, saved in retained:
                np.testing.assert_array_equal(value, saved)
            with patch.object(
                type(owner.material_transaction),
                "commit_constitutive_step",
                side_effect=RuntimeError("injected post-return commit failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "injected post-return"):
                    owner.accept(step=2, time=2e-6)
            self.assertIsNone(runtime.memory.cache)
            for name in ("cpinv", "w_ref", "w_dev", "u_plus", "u_minus"):
                np.testing.assert_array_equal(
                    getattr(runtime.memory, name)[0], state["memory"][name][0]
                )
            as_array(runtime.displacement.vec)[:] = target
            owner.advance(1e-6)
            owner.accept(step=2, time=2e-6)
            if runtime.memory.cache is None:
                self.fail("retry did not rebuild the workspace cache")
            self.assertIsNot(workspace, runtime.memory.cache[key])
