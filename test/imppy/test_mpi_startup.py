"""MPI process/platform admission, without building or loading kernels."""

import io
import os
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
from mpi4py import MPI

from imppy.mpi import execution
from imppy.mpi._platform import process_affinity

COMM = MPI.COMM_WORLD
MPI3 = MPI.Get_version() >= (3, 0)


class MPIStartupTests(unittest.TestCase):
    def test_wait_policy_precedes_numerical_imports(self) -> None:
        policy = Mock(omp_wait_policy="auto", use_mpi=True)
        with patch.dict(os.environ, clear=True), patch.object(execution, "sys") as runtime:
            runtime.modules = {}
            execution.prepare_native_runtime(policy)
            self.assertEqual(os.environ["OMP_WAIT_POLICY"], "PASSIVE")
            runtime.modules = {"numpy": object()}
            execution.prepare_native_runtime(policy)  # unchanged is safe
            policy.omp_wait_policy = "active"
            with self.assertRaisesRegex(RuntimeError, "before importing"):
                execution.prepare_native_runtime(policy)
            policy.omp_wait_policy = "invalid"
            with self.assertRaisesRegex(ValueError, "omp_wait_policy"):
                execution.prepare_native_runtime(policy)
        self.assertEqual(execution.lend_wait_policy_error(" passive ", "0"), "")
        self.assertIn("GOMP_SPINCOUNT", execution.lend_wait_policy_error("PASSIVE", "1"))
        self.assertIn("OMP_WAIT_POLICY", execution.lend_wait_policy_error(None))

    def test_serial_allocation_does_not_survive_a_rank_launch(self) -> None:
        with (
            patch.dict(os.environ, SLURM_JOB_NUM_NODES="1", SLURM_NTASKS="1", clear=True),
            patch("imppy.regncontrol.allocation.allocation_bytes", return_value=2**30),
            patch.multiple(
                execution,
                NODE_LOCAL_RANKS=1,
                NODE_LOCAL_RANKS_VERIFIED=False,
                NODE_MEMORY_ALLOCATION_BYTES=None,
            ),
        ):
            execution._admit_serial_allocation()
            self.assertTrue(execution.NODE_LOCAL_RANKS_VERIFIED)
            self.assertEqual(execution.NODE_MEMORY_ALLOCATION_BYTES, 2**30)
            os.environ["PMIX_RANK"] = "0"
            execution._admit_serial_allocation()
            self.assertFalse(execution.NODE_LOCAL_RANKS_VERIFIED)
            self.assertIsNone(execution.NODE_MEMORY_ALLOCATION_BYTES)

    def test_driver_pre_native_failures_are_agreed(self) -> None:
        """Check a rejected input or setting stops all ranks before FEM."""
        from imppy import driver
        from imppy.config import ConfigInput

        argv = [
            "--config",
            "unused.json",
            "--advanced-config",
            "unused.advanced.json",
            "--output",
            "unused-output",
        ]
        for phase in ("load", "prepare"):
            for traceback in (False, True):
                calls = []
                message = "one-rank " + phase + " failure"

                def load(*args: Any, **kwargs: Any) -> SimpleNamespace:
                    calls.append("load")
                    if phase == "load" and COMM.rank == COMM.size - 1:
                        raise OSError(message)
                    return SimpleNamespace(parallel=SimpleNamespace(omp_wait_policy="inherit"))

                def prepare(parallel: Any) -> None:
                    calls.append("prepare")
                    if phase == "prepare" and COMM.rank == COMM.size - 1:
                        raise RuntimeError(message)

                with (
                    patch.object(ConfigInput, "load", side_effect=load),
                    patch.object(execution, "prepare_native_runtime", side_effect=prepare),
                    patch("imppy.config.build_config") as build,
                    patch.object(driver, "_run") as run,
                    redirect_stderr(io.StringIO()) as errors,
                ):
                    if traceback:
                        with self.assertRaisesRegex(RuntimeError, message):
                            driver.main([*argv, "--traceback"])
                    else:
                        self.assertEqual(driver.main(argv), 2)
                    build.assert_not_called()
                    run.assert_not_called()
                self.assertEqual(
                    calls,
                    ["load"]
                    if phase == "load" and COMM.rank == COMM.size - 1
                    else ["load", "prepare"],
                )
                if not traceback:
                    if COMM.rank == 0:
                        self.assertIn(message, errors.getvalue())
                    else:
                        self.assertEqual(errors.getvalue(), "")

    @unittest.skipUnless(MPI3, "requires an MPI 3 runtime")
    def test_resource_summary_failure_is_agreed(self) -> None:
        """Check a broken root console cannot strand peers in a census."""
        for lending, prefix in (("lend", "[contact-lend]"), ("off", "[contact-reply]")):

            def unavailable(*args: Any, **kwargs: Any) -> None:
                if args and str(args[0]).startswith(prefix):
                    raise OSError("resource console unavailable")

            with (
                patch.dict("os.environ", {"OMP_WAIT_POLICY": "PASSIVE", "GOMP_SPINCOUNT": "0"}),
                patch.object(execution, "lend_admission_error", return_value=""),
                patch.object(execution, "reply_pool_error", return_value=""),
                patch("builtins.print", side_effect=unavailable),
            ):
                with self.assertRaisesRegex(RuntimeError, "resource console unavailable"):
                    execution.validate_mpi_resources(
                        COMM, threads=1, reply_threads=2, lending=lending
                    )
            self.assertFalse(execution.NODE_LOCAL_RANKS_VERIFIED)

    @unittest.skipUnless(MPI3, "requires an MPI 3 runtime")
    def test_collective_resource_admission_and_shared_node_census(self) -> None:
        # A capability missing on one process must invalidate an old
        # census, before or after creating the node communicator.
        old = COMM.rank == COMM.size - 1
        for service, reason in (
            (
                patch.object(MPI, "Get_version", return_value=(2, 2) if old else MPI.Get_version()),
                "MPI 3 or newer",
            ),
            (
                patch.object(
                    MPI,
                    "Query_thread",
                    return_value=MPI.THREAD_SINGLE if old else MPI.Query_thread(),
                ),
                "THREAD_FUNNELED",
            ),
            (
                patch.object(
                    execution,
                    "cpu_allocation_error",
                    side_effect=ValueError("inconsistent affinity"),
                ),
                "allocation validation failed",
            ),
        ):
            with service, self.assertRaisesRegex(RuntimeError, reason):
                execution.validate_mpi_resources(COMM, threads=1)
            self.assertFalse(execution.NODE_LOCAL_RANKS_VERIFIED)
        execution.validate_mpi_resources(COMM, threads=1)
        node = COMM.Split_type(MPI.COMM_TYPE_SHARED, key=COMM.rank)
        try:
            self.assertEqual(execution.NODE_LOCAL_RANKS, node.size)
            self.assertTrue(execution.NODE_LOCAL_RANKS_VERIFIED)
        finally:
            node.Free()

    @unittest.skipIf(MPI3, "exercises refusal with an actual older runtime")
    def test_older_runtime_is_refused_before_split_type(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "requires MPI 3 or newer"):
            execution.validate_mpi_resources(COMM, threads=1)
        self.assertFalse(execution.NODE_LOCAL_RANKS_VERIFIED)

    @unittest.skipUnless(MPI3, "requires an MPI 3 runtime")
    def test_rank_local_cpu_lookup_failure_is_agreed(self) -> None:
        def lookup() -> Any:
            if COMM.rank == 0:
                raise OSError("CPU placement unavailable")
            return process_affinity()

        with patch.object(execution, "process_affinity", side_effect=lookup):
            with self.assertRaisesRegex(RuntimeError, "CPU placement unavailable"):
                execution.validate_mpi_resources(COMM, threads=1)
        self.assertFalse(execution.NODE_LOCAL_RANKS_VERIFIED)

    def test_rank_reduction_and_cpu_placement(self) -> None:
        value = np.array([COMM.rank + 1], dtype=np.int64)
        total = np.zeros(1, dtype=np.int64)
        COMM.Allreduce(value, total, op=MPI.SUM)
        self.assertEqual(int(total[0]), COMM.size * (COMM.size + 1) // 2)
        self.assertTrue(all(COMM.allgather(bool(process_affinity()))))
