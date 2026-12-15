"""Shared assertions and solver construction for the functional cases."""

import io
import unittest
from contextlib import redirect_stdout
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt
from _mesh_fixture import COMM

from imppy.config import Config
from imppy.geometry.mesh import GmshMesh
from imppy.output import collective_io
from imppy.solver import ExplicitSolver

_T = TypeVar("_T")


class FeatureCase(unittest.TestCase):
    """Agree comparisons across ranks and construct a bounded solver."""

    def _check(self, condition: object, message: str) -> None:
        # Conversion can itself fail (for example an ambiguous array truth
        # value). Agree that failure before another rank enters its next
        # phase.
        collective_io(COMM, "functional check", lambda: self.assertTrue(condition, message))

    def _required(self, value: _T | None, name: str) -> _T:
        """Require the expected fixture state on every rank."""
        self._check(value is not None, f"missing {name}")
        assert value is not None
        return value

    def _close(self, actual: Any, expected: Any, **tolerance: Any) -> None:
        collective_io(
            COMM,
            "functional comparison",
            lambda: np.testing.assert_allclose(actual, expected, **tolerance),
        )

    def _solver(
        self,
        cfg: Config,
        mesh: GmshMesh,
        *,
        velocity: npt.NDArray[np.float64] | None = None,
        contact: bool = False,
        boundary: str | None = None,
        dt: float = 1e-9,
        failure_handling: str = "restore",
    ) -> ExplicitSolver:
        with redirect_stdout(io.StringIO()):
            return ExplicitSolver(
                cfg,
                mesh,
                initial_velocity=velocity,
                contact=contact,
                fixed_boundary=boundary,
                maximum_dt=dt,
                monitor=io.StringIO(),
                failure_handling=failure_handling,
            )
