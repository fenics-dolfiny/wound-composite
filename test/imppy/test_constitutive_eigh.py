"""Symmetric trial decompositions keep tensors and point-local failures."""

import unittest
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
from _material_fixture import multiplicative_inputs

from imppy.constitutive.kernels import cpp_kernels


def spectral_cases(n: int) -> npt.NDArray[np.float64]:
    rng = np.random.default_rng(10873)
    rotations: npt.NDArray[np.float64] = np.linalg.qr(rng.normal(size=(n, 3, 3)))[0]
    values: npt.NDArray[np.float64] = np.exp(rng.uniform(-3.0, 3.0, size=(n, 3)))
    values[::5] = 1.0
    values[1::5] = [1.0, 1.0, 2.0]
    values[2::5] = [1.0, 1.0 + 2e-15, 2.0]
    return (rotations * values[:, None, :]) @ rotations.transpose(0, 2, 1)


class ConstitutiveEigenTests(unittest.TestCase):
    def assert_decomposition(
        self,
        matrix: npt.NDArray[np.float64],
        values: npt.NDArray[np.float64],
        vectors: npt.NDArray[np.float64],
    ) -> None:
        scale = np.max(np.abs(matrix), axis=(1, 2))
        scale = np.where(scale > 0.0, scale, 1.0)
        normalized = matrix / scale[:, None, None]
        eigenvalues = values / scale[:, None]
        self.assertTrue(np.all(values[:, 1:] >= values[:, :-1]))
        np.testing.assert_allclose(
            eigenvalues, np.linalg.eigvalsh(normalized), rtol=0.0, atol=512 * np.finfo(float).eps
        )
        np.testing.assert_allclose(
            normalized @ vectors,
            vectors * eigenvalues[:, None, :],
            rtol=0.0,
            atol=512 * np.finfo(float).eps,
        )
        np.testing.assert_allclose(
            vectors.transpose(0, 2, 1) @ vectors,
            np.broadcast_to(np.eye(3), matrix.shape),
            rtol=0.0,
            atol=512 * np.finfo(float).eps,
        )

    def test_spectra_repeated_eigenvalues_threads_and_tails(self) -> None:
        for threads in (1, 4):
            kernel = cpp_kernels(threads)
            for n in (0, 1, 3, 4, 5, 17, 4099):
                matrix = spectral_cases(n)
                values, vectors = kernel.eigh3(matrix)
                self.assertEqual(values.shape, (n, 3))
                self.assertEqual(vectors.shape, (n, 3, 3))
                if n:
                    self.assert_decomposition(matrix, values, vectors)

    def test_extreme_ranges_zero_and_indefinite_matrices(self) -> None:
        matrix = spectral_cases(8)
        for i, exponent in enumerate((-1000, -600, -510, 0, 510, 600, 1000, 0)):
            matrix[i] = np.ldexp(matrix[i], exponent)
        matrix = np.concatenate((matrix, np.zeros((1, 3, 3)), np.diag([-2.0, 0.0, 3.0])[None]))
        large = np.eye(3)
        large[0, 1] = large[1, 0] = 1e308
        matrix = np.concatenate((matrix, large[None], spectral_cases(3)))
        for view in (matrix, matrix[::-1]):
            self.assert_decomposition(view, *cpp_kernels(1).eigh3(view))

    def test_nonconvergence_and_nonfinite_inputs_are_rejected(self) -> None:
        kernel = cpp_kernels(1)
        for bad in (np.nan, np.inf):
            for lane in range(4):
                matrix = spectral_cases(4)
                matrix[lane, 0, 0] = bad
                with self.assertRaises((ValueError, RuntimeError)):
                    kernel.eigh3(matrix)
            diagonal = np.broadcast_to(np.eye(3), (4, 3, 3)).copy()
            diagonal[0, 0, 0] = bad
            with self.assertRaises((ValueError, RuntimeError)):
                kernel.eigh3(diagonal)
        with self.assertRaises((ValueError, RuntimeError)):
            kernel.eigh3(spectral_cases(4), sweeps=1)

    def test_material_batch_matches_single_points(self) -> None:
        n = 9

        arguments = multiplicative_inputs(n, tensors=True, release=True)
        F = arguments["F"]
        F[:, 0, 0] = np.linspace(1.0, 1.05, n)
        F[:, 0, 1] = np.linspace(0.0, 0.04, n)
        F[2, 0, 0] = np.nan
        F[5, 0, 0] = -1.0
        arguments["cpinv"][6, 0, 0] = 2.0
        arguments["allow"] = np.arange(n) != 4
        kernel = cpp_kernels(1)
        batch = kernel.multiplicative_update(**arguments)
        for i in range(n):
            single = {
                k: (v[i : i + 1] if isinstance(v, np.ndarray) else v) for k, v in arguments.items()
            }
            single["jc"] = SimpleNamespace(
                **{k: v[i : i + 1] for k, v in vars(arguments["jc"]).items()}
            )
            point = kernel.multiplicative_update(**single)
            for name in ("bad", "pfloor", "mask_pl"):
                self.assertEqual(getattr(batch, name)[i], getattr(point, name)[0])
            for name in ("p", "seq_trial", "eqp", "cpinv", "w_ref", "w_dev", "u_plus", "u_minus"):
                np.testing.assert_allclose(
                    getattr(batch, name)[i],
                    getattr(point, name)[0],
                    rtol=2e-11,
                    atol=1e-5,
                    equal_nan=True,
                )
            np.testing.assert_allclose(batch.s_dev[:, i], point.s_dev[:, 0], rtol=2e-11, atol=1e-5)
            if batch.e_log is None or point.e_log is None:
                self.fail("want_tensors=True must return the elastic log strain")
            np.testing.assert_allclose(batch.e_log[:, i], point.e_log[:, 0], rtol=2e-11, atol=1e-14)
            if point.mask_pl[0]:
                j = np.flatnonzero(batch.idx_pl == i)[0]
                np.testing.assert_allclose(batch.dep_pl[j], point.dep_pl[0], rtol=2e-11, atol=1e-14)
