"""Bracketed J2 recovery resolves stress and plastic strain per point."""

import math
import unittest
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from imppy.constitutive.kernels import ConstitutiveKernels
from imppy.constitutive.plastic_return import (
    _jc_log_rate_scale,
    jc_ln_rate,
    jc_rate_tangent,
    solve_j2_consistency,
)


def solve_stress(
    stress: Callable[[npt.NDArray[np.float64], npt.NDArray[np.intp]], npt.NDArray[np.float64]],
    upper: float | npt.NDArray[np.float64],
    *,
    strength: float = 0.0,
    compact: bool = True,
) -> tuple[Any, int]:
    """Make Newton unavailable so the real fallback resolves the root."""
    upper = np.atleast_1d(np.asarray(upper, dtype=float))
    n = upper.size
    count = [0]

    def selected(
        g: npt.NDArray[np.float64], indices: npt.NDArray[np.intp]
    ) -> npt.NDArray[np.float64]:
        count[0] += 1
        return stress(g, indices)

    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        result = solve_j2_consistency(
            q_fn=lambda g: stress(g, np.arange(n)),
            dq_fn=lambda g: np.full_like(g, np.nan),
            subset_q_fn=selected if compact else None,
            q0=stress(np.zeros(n), np.arange(n)),
            k0=np.ones(n),
            gmax=upper,
            ep=np.zeros(n),
            y0=np.full(n, strength),
            dt=1.0,
            A=np.full(n, strength),
            B=np.zeros(n),
            n=np.ones(n),
            C=0.0,
            m=0.0,
            cap=np.inf,
            epsdot0=None,
            use_rate=False,
        )
    return result, count[0]


def test_unrepresentable_root_with_valid_bracket(material_ops: ConstitutiveKernels) -> None:
    # f(g) = 1.5 - 15g - (1 + 2g**0.001) decreases strictly on [0, 0.1].
    # It changes sign before the first positive binary64 number.
    assert 1.0 < 1.5 < 1.0 + 2.0 * math.ulp(0.0) ** 0.001
    one, zero = np.ones(1), np.zeros(1)
    with pytest.raises(RuntimeError, match="final residual") as failure:
        material_ops.solve_j2_linear(
            q0=1.5 * one,
            k0=15 * one,
            gmax=0.1 * one,
            ep=zero,
            y0=one,
            dt=1.0,
            A=one,
            B=2 * one,
            n=0.001 * one,
            C=zero,
            cap=10 * one,
            epsdot0=one,
            use_rate=False,
        )
    assert "bracket did not hold" not in str(failure.value)


class J2FallbackTests(unittest.TestCase):
    def test_scaled_rate_derivative(self) -> None:
        # C/g overflows in one lane and underflows in the other.
        high, low = 2.0**600, 2.0**-600
        result = jc_rate_tangent(
            np.array([low, high, high]),
            np.array([high, low, high]),
            np.array([low, high, low]),
            np.array([True, True, False]),
            thermal=0.5,
        )
        np.testing.assert_array_equal(result, [0.5 * high, 0.5 * low, 0])

    def test_broadcast_rate_in_compact_fallback(self) -> None:
        """Only point two needs bisection. Its reference rate is shared."""
        selected: list[int] = []

        def compact(
            g: npt.NDArray[np.float64], indices: npt.NDArray[np.intp]
        ) -> npt.NDArray[np.float64]:
            selected.extend(indices.tolist())
            return 2.0 - 2.0 * g

        def solve(rate: bool, reference: npt.NDArray[np.float64] | None) -> npt.NDArray[np.float64]:
            return solve_j2_consistency(
                q_fn=lambda g: 2.0 - 2.0 * g,
                dq_fn=lambda g: np.full_like(g, np.nan),
                subset_q_fn=compact,
                q0=np.full(3, 2.0),
                k0=np.full(3, 2.0),
                gmax=np.ones(3),
                ep=np.zeros(3),
                y0=np.ones(3),
                dt=0.1,
                A=np.ones(3),
                B=np.zeros(3),
                n=np.ones(3),
                C=np.array([0.0, 0.0, 0.1]),
                m=0.0,
                cap=np.inf,
                epsdot0=reference,
                use_rate=rate,
            )

        result = solve(True, np.ones(1))
        self.assertEqual(set(selected), {2})
        np.testing.assert_array_equal(result[:2], [0.5, 0.5])
        g = result[2]
        self.assertLess(abs(1.0 - 2.0 * g - 0.1 * math.log(g / 0.1)), 2e-10)
        np.testing.assert_array_equal(solve(False, None), np.full(3, 0.5))
        with self.assertRaisesRegex(ValueError, "reference strain rate"):
            solve(True, None)

    def test_log_rate_output_views(self) -> None:
        """Overlapping views must use the original input data."""
        values = np.array([0.0, 2.0, 4.0, -1.0])
        out = values[1:]
        self.assertIs(jc_ln_rate(values[:-1], 0.5, 2.0, out=out), out)
        np.testing.assert_array_equal(out, np.log([1.0, 2.0, 4.0]))
        before = out.copy()
        with self.assertRaisesRegex(ValueError, "broadcast shape"):
            jc_ln_rate(values, 0.5, 2.0, out=out)
        np.testing.assert_array_equal(out, before)

        # Aliased factors produce overflow and underflow.
        scales = np.array([2.0**-600, 2.0**600])
        expected = 1200 * math.log(2.0)
        np.testing.assert_allclose(
            _jc_log_rate_scale(scales, scales), [-expected, expected], rtol=1e-15
        )
        jc_ln_rate(1.0, scales, scales, out=scales)
        np.testing.assert_allclose(scales, [expected, 0.0], rtol=1e-15)

    def test_curved_stress_stops_before_adjacent_floats(self) -> None:
        root = 0.2137
        q0 = 1.0 + root + 0.7 * root * root

        def stress(
            g: npt.NDArray[np.float64], indices: npt.NDArray[np.intp] | None
        ) -> npt.NDArray[np.float64]:
            return q0 - g - 0.7 * g * g

        for compact in (False, True):
            result, calls = solve_stress(stress, 1.0, strength=1.0, compact=compact)
            self.assertLessEqual(abs(result[0] - root) / root, 6e-11)
            self.assertLessEqual(abs(stress(result, None)[0] - 1.0) / q0, 1e-10)
            if compact:
                # Endpoint evaluations plus roughly 35 bracket halvings;
                # adjacent-float refinement needs more than 50 here.
                self.assertLess(calls, 45)

    def test_flat_residual_also_resolves_strain(self) -> None:
        root = 0.613

        def stress(
            g: npt.NDArray[np.float64], indices: npt.NDArray[np.intp]
        ) -> npt.NDArray[np.float64]:
            return (root - g) ** 3

        result, calls = solve_stress(stress, 1.5)
        self.assertLessEqual(abs(result[0] - root) / root, 6e-11)
        self.assertLess(calls, 45)

    def test_tiny_and_subnormal_roots(self) -> None:
        for root, upper in ((1e-100, 1.0), (1e-280, 1.0), (1e-310, 1e-307)):

            def stress(
                g: npt.NDArray[np.float64], indices: npt.NDArray[np.intp]
            ) -> npt.NDArray[np.float64]:
                return 1.0 - g / root

            result, _ = solve_stress(stress, upper)
            self.assertLessEqual(abs((result[0] - root) / root), 6e-11)

        # The midpoint between zero and the smallest positive float rounds
        # to zero. The final residual check must reject that approximation.
        root = np.nextafter(0.0, 1.0)
        with self.assertRaises(RuntimeError):
            solve_stress(lambda g, indices: 1.0 - g / root, 1e-307)

    def test_converged_points_freeze_independently(self) -> None:
        roots: npt.NDArray[np.float64] = np.array([0.2137, 1e-100])

        def stress(
            g: npt.NDArray[np.float64], indices: npt.NDArray[np.intp]
        ) -> npt.NDArray[np.float64]:
            return 1.0 - g / roots[indices]

        together, _ = solve_stress(stress, np.ones(2))
        for i, root in enumerate(roots):
            alone, _ = solve_stress(lambda g, indices: 1.0 - g / root, 1.0)
            self.assertEqual(together[i], alone[0])

    def test_bad_brackets_and_nonfinite_residuals_fail(self) -> None:
        for stress in (
            lambda g, indices: np.ones_like(g),
            lambda g, indices: np.full_like(g, np.nan),
            lambda g, indices: np.where((g > 0.45) & (g < 0.55), np.nan, 0.8 - g * g),
        ):
            for compact in (False, True):
                with self.assertRaises(RuntimeError):
                    solve_stress(stress, 1.0, compact=compact)
