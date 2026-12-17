"""Core-lending coupon; run with one hard CPU per rank and PASSIVE OpenMP.

Exercises physical contact and a deliberately imbalanced, plastic fused
constitutive update. Completion-waiting ranks must actually grant cores.
"""

import io
import os
import sys
import threading
import unittest
from contextlib import redirect_stdout
from types import ModuleType
from typing import Any

import mpi4py

# The thread level must be set before anything below starts MPI.
mpi4py.rc.thread_level = "funneled"
import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402
import pytest  # noqa: E402
from _mesh_fixture import configuration, mesh_fixture, run  # noqa: E402
from mpi4py import MPI  # noqa: E402

from imppy.output import collective_io  # noqa: E402
from imppy.reporting.runtime import collect_performance, lending_report_lines  # noqa: E402
from imppy.solver import ExplicitSolver  # noqa: E402

COMM = MPI.COMM_WORLD


@pytest.mark.parametrize(
    ("regions", "slow", "delay", "index", "mean", "p90", "verdict"),
    [
        (49, 6, 21, 17, 4.3, 24, "reported, not gated"),
        (50, 6, 21, 17, 4.3, 24, "wake gate FAIL"),
        (50, 6, 16, 16, 3.7, 20, "wake gate PASS"),
        (50, 5, 16, 16, 3.4, 3, "wake gate PASS"),
    ],
)
def test_pooled_lending_delays(
    regions: int, slow: int, delay: int, index: int, mean: float, p90: int, verdict: str
) -> None:
    """Pool individual starts, even when borrowers have different loads."""
    # Native bins 4, 16 and 17 span [2, 3), [16, 20) and [20, 24) us.
    # 214 us over 50 starts rounds to 4.3 us, over 49 regions to 4.4 us.
    assert lending_report_lines([(0, {}, 0, {}, {}, None)]) == []
    metrics: list[dict[str, object]] = [{}]  # Rank zero never borrows.
    for joined, starts, us, slot in ((regions - slow, 50 - slow, 2, 4), (slow, slow, delay, index)):
        ramp = [0] * 64
        ramp[slot] = joined
        lending = dict(
            regions=joined,
            requests=joined,
            regions_joined=joined,
            ramp_first_bins=ramp,
            start_regions=[joined, 0, 0, 0],
            start_count=[starts, 0, 0, 0],
            start_ns_sum=[starts * us * 1000, 0, 0, 0],
            start_bins=[[0] * slot + [starts], [], [], []],
        )
        metrics.append({"lending": lending})
    _, joins, delays, borrowers = lending_report_lines(
        [(rank, {}, 0, {}, data, None) for rank, data in enumerate(metrics)]
    )
    assert f"n {regions} median in [2.0, 3.0] us, p90 <= {p90}.0 us" in joins
    assert "to the full team n 0" in joins
    assert (
        f"same CCX regions {regions} n 50 mean {mean} us "
        f"median >= 2.0 us p90 <= {p90}.0 us: {verdict}"
    ) in delays
    assert f"[{delay}.0, None, None, None]" in borrowers


@unittest.skipUnless(sys.platform.startswith("linux"), "core lending requires Linux")
@unittest.skipUnless(COMM.size >= 2, "requires at least two hard-pinned MPI ranks")
class CoreLendingTests(unittest.TestCase):
    def test_collective_setup_refusal(self) -> None:
        """All ranks reject invalid teams before shared allocation."""
        from _contact_fixture import contact_extension

        contact = contact_extension()
        before = contact.node_lending_setup_calls()
        with self.assertRaisesRegex(RuntimeError, "rank 0: core lending reply team"):
            contact.setup_node_lending(COMM.py2f(), 1 if COMM.rank == 0 else 2, True)
        with self.assertRaisesRegex(RuntimeError, "configuration differs across ranks"):
            contact.setup_node_lending(COMM.py2f(), 2, COMM.rank != 0)
        after = contact.node_lending_setup_calls()
        for key in ("Comm_split_type", "Win_allocate_shared", "Barrier"):
            self.assertEqual(after[key], before[key])
        self.assertEqual(after["Allgatherv"] - before["Allgatherv"], 2)

    def _check_thread_placement(self, original_home: tuple[int, ...]) -> None:
        placement = []

        def observe_new_thread() -> None:
            placement.append(tuple(sorted(os.sched_getaffinity(0))))

        observer = threading.Thread(target=observe_new_thread)
        observer.start()
        observer.join(timeout=10)

        def check_placement() -> None:
            self.assertFalse(observer.is_alive())
            self.assertEqual(
                placement, [original_home], "a new background thread escaped its rank home CPU"
            )

        collective_io(COMM, "lending thread placement", check_placement)

    def _check_report(
        self,
        solver: ExplicitSolver,
        constitutive: ModuleType,
        contact_row: dict[str, Any],
        material_row: dict[str, Any],
    ) -> None:
        # Include constitutive work after the last contact call.
        engine = solver.contact.runtime.engine
        counts: dict[str, Any] = {}
        with redirect_stdout(io.StringIO()) as console:
            collect_performance(
                comm=COMM,
                timing={},
                plastic_points=[0],
                engine=engine,
                counts=counts,
                rank_rows=[],
                step=solver.step,
            )
        if engine is None:
            self.fail("missing distributed contact engine")
        rows = counts["measured"]["contact_per_rank"]
        local = rows[COMM.rank]
        expected = dict(material_row, constitutive=constitutive.hypo_step_lending())
        self.assertEqual(local["lending"], dict(contact_row, i6c=expected))
        self.assertIsNone(local["exchange_seconds"])
        self.assertIsNone(local["geometry_bound_reuse_count"])
        self.assertIsInstance(engine.stats.exchange_seconds, float)
        for total, key in (
            ("contact_exchange_bytes", "received_bytes"),
            ("contact_master_faces", "owned_faces"),
            ("contact_slaves", "owned_slaves"),
            ("contact_ghost_vertices_peak_sum", "ghost_vertices_peak"),
        ):
            self.assertEqual(counts[total], sum(r[key] for r in rows), total)
        self.assertEqual("[contact-lend]" in console.getvalue(), COMM.rank == 0)

    def _check_updates(self, contact: ModuleType, constitutive: ModuleType, address: int) -> None:
        from _material_fixture import hypo_inputs

        def update(*, direct: bool = False) -> tuple[npt.NDArray[np.float64], ...]:
            n = 65536
            args, history = hypo_inputs(n, shear=0.2, trace=np.zeros(n))
            args.update(
                p_bound=np.full(n, 100.0),
                cell_increment=np.zeros(n) if direct else None,
                work_totals=direct,
            )
            output = constitutive.hypo_step(**args)
            self.assertEqual(output[0], 0, output[1])
            return history

        constitutive.set_hypo_step_lending(0)
        reference = collective_io(
            COMM,
            "constitutive reference update",
            lambda: update() if COMM.rank == 1 else None,
        )
        constitutive.set_hypo_step_lending(address, 0, 64)
        for _ in range(3):
            COMM.Barrier()
            error = None
            try:
                actual = update(direct=True) if COMM.rank == 1 else None
            except Exception as exc:
                error = exc
            # Waiting ranks must serve this window even when the owner
            # fails locally. Do not put this collective inside local
            # work.
            contact.constitutive_lend_window(COMM.py2f())

            def check_update() -> None:
                if error is not None:
                    raise error
                if COMM.rank == 1:
                    assert actual is not None and reference is not None
                    for value, expected in zip(actual, reference, strict=True):
                        np.testing.assert_allclose(value, expected, rtol=2e-13, atol=2e-13)

            collective_io(COMM, "lent constitutive update", check_update)

    def test_contact_and_imbalanced_constitutive_update(self) -> None:
        from imppy.mpi._platform import process_affinity

        original_home = process_affinity()
        from _contact_fixture import contact_extension

        from imppy.constitutive.kernels import cpp_kernels as constitutive_kernels

        contact = contact_extension()
        constitutive_kernels(1)
        from imppy.constitutive.cpp import _constitutive_cpp as constitutive  # type: ignore[attr-defined]

        cfg = configuration(
            parallel=dict(
                contact_core_lending="lend",
                constitutive_core_lending="lend",
                contact_reply_threads=min(3, COMM.size),
                contact_lend_bytes=1,
            ),
            kernels=dict(use_cpp=True),
        )
        try:
            with mesh_fixture() as mesh:
                velocity = np.zeros_like(mesh.coordinates)
                velocity[mesh.coordinates[:, 2] < 0.0, 2] = 100.0
                if COMM.size >= 3:
                    with redirect_stdout(io.StringIO()):
                        solver = ExplicitSolver(
                            cfg,
                            mesh,
                            fixed_boundary=None,
                            contact=True,
                            initial_velocity=velocity.T.ravel(),
                            maximum_dt=2e-9,
                        )
                        record = run(solver, 3e-8)
                    self.assertGreater(
                        COMM.allreduce(float(record["stored_contact_energy"]), op=MPI.MAX), 0.0
                    )
                else:
                    # Two ranks exercise the native host protocol directly.
                    # Production FEM retains its coordinator + two workers.
                    contact.setup_node_lending(COMM.py2f(), 2, True)
            address = int(contact.constitutive_lending_services())
            collective_io(COMM, "lending service address", lambda: self.assertGreater(address, 0))
            self._check_thread_placement(original_home)
            contact_records = COMM.allgather(
                collective_io(
                    COMM,
                    "contact lending counters",
                    lambda: dict(contact.contact_lending_counters()),
                )
            )

            def check_window() -> None:
                window = contact.node_lending_counters()
                self.assertIn(window.pop("window_pad"), range(64))
                for name, value in window.items():
                    self.assertEqual(value, contact_records[COMM.rank][name], name)

            collective_io(COMM, "shared window counters", check_window)
            if COMM.size >= 3:
                self.assertGreater(sum(row["granted"] for row in contact_records), 0)
                self.assertGreater(sum(row["worker_busy_ns"] for row in contact_records), 0)
            anomalies = (
                "pin_failures",
                "master_pin_failures",
                "cpu_mismatch",
                "tid_mismatch",
                "fp_mismatch",
                "reclaim_violations",
                "offer_anomalies",
                "inbox_overflow",
                "release_anomalies",
                "items_ungranted",
                "main_off_core",
                "wake_off_home",
            )
            for row in contact_records:
                for key in anomalies:
                    self.assertEqual(row[key], 0, (key, row))
            if COMM.rank == 0:
                print(
                    "contact lending witness:",
                    [(row["requests"], row["granted"], row["items"]) for row in contact_records],
                    flush=True,
                )
            self._check_updates(contact, constitutive, address)
            records = COMM.allgather(
                collective_io(
                    COMM,
                    "constitutive lending counters",
                    lambda: dict(contact.constitutive_lending_counters()),
                )
            )
            self.assertGreater(sum(row["granted"] for row in records), 0)
            self.assertGreater(sum(row["items"] for row in records), 0)
            if COMM.size >= 3:
                self._check_report(
                    solver, constitutive, contact_records[COMM.rank], records[COMM.rank]
                )
            for row in records:
                for key in (
                    *anomalies,
                    "cross_mechanism_anomalies",
                    "cross_mechanism_anomalies_contact",
                    "pool_recreated",
                    "pool_recreated_contact",
                ):
                    self.assertEqual(row[key], 0, (key, row))
            if COMM.rank == 0:
                print(
                    "lending witness:",
                    [(row["granted"], row["items"]) for row in records],
                    flush=True,
                )
        finally:
            constitutive.set_hypo_step_lending(0)
            contact.release_node_lending()
            collective_io(
                COMM,
                "restored lending affinity",
                lambda: self.assertEqual(process_affinity(), original_home),
            )
