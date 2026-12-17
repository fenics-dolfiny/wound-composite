"""Installed sparse-worker numerical, resource and lifetime contracts.

Run outside MPI after building the native bundles. The manufactured problem
projects zero onto x >= (1, 2), with unique primal and dual solution (1,
2).
"""

import subprocess
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt
from _contact_fixture import contact_extension
from _process_fixture import owner_process

from imppy.regncontrol.kernels import cpp_kernels


def workers(binary: Path) -> set[int]:
    """Return actual worker processes, independent of native pool state."""
    result = set()
    for path in Path("/proc").iterdir():
        if path.name.isdigit():
            try:
                if (path / "exe").resolve() == binary:
                    result.add(int(path.name))
            except OSError:
                pass
    return result


@unittest.skipUnless(sys.platform.startswith("linux"), "isolated sparse workers require Linux")
class SparseWorkerTests(unittest.TestCase):
    extension: ModuleType
    binary: Path

    @classmethod
    def setUpClass(cls) -> None:
        cpp_kernels(1)
        from imppy.regncontrol.cpp import _regncontrol_cpp  # type: ignore[attr-defined]

        cls.extension = _regncontrol_cpp
        cls.binary = Path(_regncontrol_cpp.__file__).parent / "_imppy_sparse_coarse_worker"
        cls.binary = cls.binary.resolve()

    def setUp(self) -> None:
        self.extension.coarse_worker_shutdown()
        self.packet = (
            np.array([0, 1, 2], np.int64),
            np.array([0, 1], np.int64),
            np.ones(2),
            2,
            np.array([1.0, 2.0]),
            np.full(2, 1e-8),
            np.full(2, 1e-8),
            8192,
        )

    def tearDown(self) -> None:
        self.extension.coarse_worker_shutdown()

    def test_worker_bootstrap(self) -> None:
        launcher = self.binary.with_name("_imppy_limit_exec")
        for program in (launcher, self.binary):
            stamp = subprocess.check_output([program, "--source-sha256"], timeout=10, text=True)
            self.assertEqual(stamp.strip(), self.extension.SOURCE_SHA256)

        # A missing worker distinguishes a failed exec (68) from a
        # malformed request (64), before any numerical library loads.
        limit = 64 * 1024**2
        with TemporaryDirectory() as folder:
            missing = Path(folder) / "missing"
            for args, status in (
                (("-1",), 64),
                ((limit, limit, limit), 64),
                ((limit, limit + 1, 0), 64),
                (("--serve", limit + 1), 64),
                ((limit,), 68),
                ((limit, limit * 2, 4096), 68),
                (("--serve", limit), 68),
            ):
                with self.subTest(args=args):
                    cmd = [str(launcher), str(missing), *map(str, args)]
                    self.assertEqual(subprocess.run(cmd, timeout=10).returncode, status)

    def test_single_halfspace(self) -> None:
        # The KKT solution for (3, -4) @ x >= h has multiplier h+/25.
        project = self.extension.coarse_projection
        row = np.array([0, 2]), np.array([0, 1]), np.array([3.0, -4.0]), 2
        tol = np.array([1e-8])
        for h, expected in ((50.0, 2.0), (-1.0, 0.0)):
            ok, dual, work = project(*row, np.array([h]), tol, tol, 4096)
            self.assertTrue(ok)
            np.testing.assert_array_equal(dual, [expected])
            self.assertEqual(work, 0)
        ok, dual, work = project(*row, np.ones(1), np.zeros(1), tol, 4096)
        self.assertFalse(ok)
        np.testing.assert_array_equal(dual, [0.0])
        self.assertEqual(work, 0)

    def test_warm_start_validation(self) -> None:
        ext, packet = self.extension, self.packet
        good = np.ones(2)
        for primal, dual, message in (
            (None, good, "require both"),
            ([1, 2], good, "primal seed requires a float64 array"),
            (good, [1, 2], "dual seed requires a matching primal"),
            (good[::-1], good, "primal seed requires aligned"),
            (good, good[:1], "dual seed requires aligned"),
            (np.array([1.0, np.inf]), good, "primal seed must be finite"),
            (good, -good, "dual seed must be finite and nonnegative"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                ext.coarse_projection_with_dual(*packet, primal, dual)

    def test_malformed_component_rejects_entire_batch(self) -> None:
        ext, packet = self.extension, self.packet
        for invalid, message in (
            (packet[:-1], "argument tuples"),
            ((*packet, np.ones(2, np.float32)), "exact array operands"),
            ((*packet, np.full(2, np.nan)), "primal seed must be finite"),
            ((*packet, np.ones(2), -np.ones(2)), "dual seed must be finite and nonnegative"),
            ((*packet[:-1], 8192.0), "dimensions or retained bytes"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                ext.coarse_projection_batch((packet, invalid), 32768)
        for slot, value, message in (
            (0, np.array([0, 3, 2]), "offsets"),
            (1, np.array([0, 2**40]), "coefficient or column"),
            (3, 0, "dimensions"),
            (5, np.array([0.0, -1.0]), "row data"),
        ):
            bad = (*packet[:slot], value, *packet[slot + 1 :])
            with self.subTest(slot=slot), self.assertRaisesRegex(ValueError, message):
                ext.coarse_projection(*bad)
            with self.subTest(slot=slot), self.assertRaisesRegex(ValueError, message):
                ext.coarse_projection_batch((packet, bad), 32768)

    def test_cold_warm_paired_and_mixed_batch(self) -> None:
        ext, packet = self.extension, self.packet
        original = [a.copy() for a in packet if isinstance(a, np.ndarray)]
        for persistent in (False, True):
            for seed in (None, np.array([0.9, 1.9])):
                ok, dual, work = ext.coarse_projection(*packet, seed, persistent=persistent)
                self.assertTrue(ok)
                np.testing.assert_allclose(dual, [1.0, 2.0], atol=2e-8, rtol=0.0)
                self.assertGreater(work, 0)
            ok, dual, _ = ext.coarse_projection_with_dual(
                *packet, np.array([0.9, 1.9]), np.array([0.8, 1.8]), persistent=persistent
            )
            self.assertTrue(ok)
            np.testing.assert_allclose(dual, [1.0, 2.0], atol=2e-8, rtol=0.0)
            half = (
                np.array([0, 1], np.int64),
                np.array([0], np.int64),
                np.array([2.0]),
                1,
                np.array([3.0]),
                np.array([1e-8]),
                np.array([1e-8]),
                4096,
            )
            ok, duals, _ = ext.coarse_projection_batch(
                (half, packet, (*packet, np.array([1.0, 2.0]))), 32768, persistent=persistent
            )
            self.assertTrue(ok)
            expected_duals: tuple[list[float] | npt.NDArray[Any], ...] = (
                [0.75],
                [1.0, 2.0],
                [1.0, 2.0],
            )
            self.assertEqual(
                len(duals), len(expected_duals), "one dual array per requested problem"
            )
            for actual, expected in zip(duals, expected_duals):
                np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=0.0)
        for actual, expected in zip((a for a in packet if isinstance(a, np.ndarray)), original):
            np.testing.assert_array_equal(actual, expected)

    def test_resource_admission_and_invalid_input(self) -> None:
        packet = self.packet
        for persistent in (False, True):
            refused = self.extension.coarse_projection(
                *packet[:-1], 64 * 1024**2, persistent=persistent
            )
            self.assertFalse(refused[0])
            ok, dual, _ = self.extension.coarse_projection(
                *packet, workspace_bytes=128 * 1024**2, persistent=persistent
            )
            self.assertTrue(ok)
            np.testing.assert_allclose(dual, [1.0, 2.0], atol=2e-8, rtol=0.0)
        project, batch = self.extension.coarse_projection, self.extension.coarse_projection_batch
        limit = 64 * 1024**2
        for workspace in (limit - 1, limit + 1):
            with self.assertRaisesRegex(ValueError, "workspace budget"):
                project(*packet, workspace_bytes=workspace)
            with self.assertRaisesRegex(ValueError, "workspace budget"):
                batch((packet,), 8192, workspace_bytes=workspace)
        with self.assertRaisesRegex(ValueError, "component count"):
            batch((), 8192)
        # Even a cold packet needs space beyond the retained inputs.
        tight = (*packet[:-1], limit - 1, np.ones(2))
        ok, dual, work = project(*tight)
        self.assertFalse(ok)
        self.assertEqual((dual.size, work), (0, 0))
        self.assertEqual(batch((tight,), limit - 1), (False, (), ()))
        self.assertEqual(batch((packet,), limit - 1), (False, (), ()))

    def test_persistent_reuse_and_shutdown(self) -> None:
        before = workers(self.binary)
        for attempt in range(3):
            self.assertTrue(self.extension.coarse_projection(*self.packet, persistent=True)[0])
            current = workers(self.binary) - before
            self.assertEqual(len(current), 1)
            if attempt == 0:
                first = current
            self.assertEqual(current, first)
        self.extension.coarse_worker_shutdown()
        self.assertEqual(workers(self.binary), before)

    def test_worker_dies_with_owner(self) -> None:
        before = workers(self.binary)
        program = """
import numpy as np,sys
from imppy.regncontrol.kernels import cpp_kernels
cpp_kernels(1)
from imppy.regncontrol.cpp import _regncontrol_cpp as ext
ok,*_=ext.coarse_projection(np.array([0,1,2],np.int64),np.array([0,1],np.int64),
    np.ones(2),2,np.array([1.,2.]),np.full(2,1e-8),np.full(2,1e-8),8192,persistent=True)
assert ok
print('ready',flush=True)
sys.stdin.readline()
"""
        with (
            TemporaryDirectory() as folder,
            owner_process(
                Path(folder) / "owner.log", program, ready_timeout=30, exit_timeout=10
            ) as (process, line),
        ):
            self.assertEqual(line, "ready")
            self.assertEqual(len(workers(self.binary) - before), 1)
            process.kill()
            process.wait(timeout=10)
            deadline = time.monotonic() + 10
            while workers(self.binary) - before and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual(workers(self.binary), before)


class IntegerAbiTests(unittest.TestCase):
    def test_large_contact_identities_and_int64_results(self) -> None:
        from imppy.contact.spatial import pack_candidate_reply, remap_candidates

        ext = contact_extension()
        faces = np.array([2**40 + 9, 2**40 + 3, 2**40 + 17], dtype=np.int64)
        candidates, history = np.array([2, 0, 2], np.int64), np.array([1], np.int64)
        result = ext.pack_candidate_reply(candidates, history, faces)
        reference = pack_candidate_reply(candidates, history, faces)
        self.assertEqual(len(result), len(reference), "contact packing result fields")
        for actual, expected in zip(result, reference):
            self.assertEqual(actual.dtype, np.dtype("int64"))
            np.testing.assert_array_equal(actual, expected)
        offsets = np.array([0, 2, 3], np.int64)
        ids = faces[candidates]
        result = ext.remap_candidates(offsets, ids, faces)
        reference = remap_candidates(offsets, ids, faces)
        self.assertEqual(len(result), len(reference), "contact remapping result fields")
        for actual, expected in zip(result, reference):
            self.assertEqual(actual.dtype, np.dtype("int64"))
            np.testing.assert_array_equal(actual, expected)

    def test_large_constitutive_connectivity_is_refused_without_truncation(self) -> None:
        from imppy.constitutive.kernels import cpp_kernels as constitutive_kernels

        constitutive_kernels(1)
        from imppy.constitutive.cpp import _constitutive_cpp as ext  # type: ignore[attr-defined]

        vertices = np.arange(8, dtype=np.int64)[None, :]
        vertices[0, 0] = 2**40
        with self.assertRaises(ValueError):
            ext.table_piola_scatter(
                vertices,
                np.array([0, 1], np.int64),
                np.zeros((1, 8, 3)),
                np.ones(1),
                np.ones(1),
                np.zeros((1, 3, 3)),
                8,
            )


def test_native_scalar_arithmetic_at_binary64_limits() -> None:
    ext = contact_extension()
    unit = float(np.nextafter(0.0, 1.0))
    assert ext.py_hypot(-3 * unit, 4 * unit) == 5 * unit
    assert np.isnan(ext.np_clip(1.0, np.nan, 2.0))
    assert np.signbit(ext.np_clip(0.0, -0.0, 1.0))
    assert not np.signbit(ext.np_clip(-0.0, -1.0, 0.0))
    # A subnormal pivot has no finite reciprocal. The exact multiplier
    # below it is 1/2 and the determinant is 2*unit*(2-1/2).
    assert ext.det3([[2 * unit, 1, 0], [unit, 2, 0], [0, 0, 1]]) == 3 * unit
