"""Checks for run inspection and optional contact-capture diagnostics."""

import hashlib
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, NoReturn
from unittest.mock import Mock, patch

import numpy as np
import numpy.typing as npt

from imppy.contact.kernels import python_kernels
from imppy.tools import check_native_threads, inspect_run
from imppy.tools import contact_capture as capture
from imppy.tools.contact_capture_runtime import CaptureObserver


def captured_geometry() -> dict[str, npt.NDArray[Any]]:
    """Return two HEX cells with opposed faces, both pass directions."""
    cube = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        dtype=float,
    )
    x = np.vstack((cube, cube + np.array([0, 0, 1.1])))
    forward, reverse = np.arange(8, 12), np.arange(4, 8)
    nodes = np.r_[forward, reverse, 0]
    selection = np.zeros((len(forward), capture.WIDTH["fselect"]))
    selection[:, 1] = forward
    selection[:, 3] = capture.FW_CAPTURED
    selection[:, capture.FSELECT_FACE] = 0
    selection[:, capture.FSELECT_D2] = 0.01
    reverse_selection = np.zeros((len(reverse), capture.WIDTH["sel"]))
    reverse_selection[:, 0] = reverse
    reverse_selection[:, 2] = 0.01
    tracker = np.full(len(x), -1, dtype=np.int64)
    tracker[8] = 0
    return dict(
        x=x,
        ref=x.copy(),
        nodes=nodes,
        nodes_pass=np.r_[np.zeros(4), np.ones(4), -1],
        plate_faces=np.array([[4, 5, 6, 7]]),
        bullet_faces=np.array([[8, 11, 10, 9]]),
        plate_face_owner=np.array([0]),
        bullet_face_owner=np.array([1]),
        plate_owner_idx=np.arange(8),
        plate_owner_cnt=np.array([8]),
        bullet_owner_idx=np.arange(8, 16),
        bullet_owner_cnt=np.array([8]),
        sigma_plate=np.array([[4, 5, 6, 7]]),
        sigma_bullet=np.array([[8, 11, 10, 9]]),
        plate_ring_offsets=np.array([0, 1]),
        plate_ring_faces=np.array([0]),
        pre_cell_last_master_face=tracker,
        pre_cell_last_master_xieta=np.zeros((len(x), 2)),
        cells_vertices=np.arange(16).reshape(2, 8),
        cells_nvert=np.array([8, 8]),
        cells_body=np.array([0, 1]),
        cell_activity=np.ones(2),
        plate_face_activity=np.ones(1),
        bullet_face_activity=np.ones(1),
        active_node_mask=np.ones(len(x)),
        pass_physical=np.ones(2, dtype=bool),
        slave_nodes=forward,
        plate_slave_nodes=reverse,
        rec_fselect=selection,
        rec_sel=reverse_selection,
        parameters=np.array([0.0, 0.1, 0.5, 1e-12, 0.1]),
    )


class RunInspectionTests(unittest.TestCase):
    def test_summary_streams_past_unused_rows_and_keeps_completion_assessment(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            status = dict(
                status="ABORTED_ERROR",
                steps=7,
                timing=dict(
                    initialization_seconds=2,
                    loop_seconds=0.07,
                    finalization_seconds=1,
                    mean_loop_ms_per_accepted_increment=10,
                ),
                sampled_quality={"samples": 3},
                removal={"damage": {"cells": 2}},
            )
            (path / "run_status.json").write_text(json.dumps(status))
            (path / "history.jsonl").write_text(
                "unused invalid earlier row\n\n" + json.dumps(dict(time=1e-6)) + "\n"
            )
            output = StringIO()
            with redirect_stdout(output):
                self.assertEqual(inspect_run.main([folder]), 0)
            self.assertIn("Status: ABORTED_ERROR", output.getvalue())
            self.assertIn("Last saved observation [s]: 1e-06", output.getvalue())
            for detail in (
                "[s]: 2 / 0.07 / 1",
                "[ms/accepted increment]: 10",
                'Sampled quality: {"samples": 3}',
                'Removal: {"damage": {"cells": 2}}',
            ):
                self.assertIn(detail, output.getvalue())
            last, rows = inspect_run._read_history(path / "history.jsonl", collect=False)
            self.assertEqual(last, dict(time=1e-6))
            self.assertEqual(rows, [])

    def test_plot_collection_rejects_bad_rows_with_their_line_number(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "run_status.json").write_text('{"status":"COMPLETED"}')
            (path / "history.jsonl").write_text("\ninvalid\n")
            with (
                redirect_stdout(StringIO()),
                redirect_stderr(StringIO()) as errors,
                self.assertRaises(SystemExit) as failure,
            ):
                inspect_run.main([folder, "--plot", str(path / "figure")])
            self.assertEqual(failure.exception.code, 2)
            self.assertIn("history.jsonl line 2:", errors.getvalue())

    def test_null_accounts_are_unavailable_and_invalid_objects_have_clear_errors(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            status = dict(
                status="ABORTED_ERROR", energy=None, momentum=None, timing=None, model_validity=None
            )
            (path / "run_status.json").write_text(json.dumps(status))
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(inspect_run.main([folder]), 0)
            self.assertIn("Energy account: not measured", output.getvalue())
            file = path / "run_status.json"
            file.write_text('{"status":42}')
            with self.assertRaisesRegex(ValueError, "run_status.json: status must be a string"):
                inspect_run._read_status(file)
            for key, value in (
                ("energy", []),
                ("model_validity", "bad"),
                ("reporting_flags", "bad"),
            ):
                (path / "run_status.json").write_text(json.dumps({**status, key: value}))
                with (
                    self.subTest(key=key),
                    redirect_stdout(StringIO()),
                    redirect_stderr(StringIO()) as errors,
                    self.assertRaises(SystemExit) as failure,
                ):
                    inspect_run.main([folder])
                self.assertEqual(failure.exception.code, 2)
                self.assertIn("run_status.json: " + key, errors.getvalue())

    def test_bad_history_objects_and_values_fail_with_line_context(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "history.jsonl"
            row: object
            for row in (
                None,
                [],
                {},
                {"time": None},
                {"time": True},
                {"time": "bad"},
                {"time": 10**400},
                {"time": 1.0, "strain_energy": float("nan")},
            ):
                path.write_text("\n" + json.dumps(row) + "\n")
                for collect in (False, True):
                    with (
                        self.subTest(row=str(row)[:50], collect=collect),
                        self.assertRaisesRegex(ValueError, "history.jsonl line 2:"),
                    ):
                        inspect_run._read_history(path, collect=collect)

    def test_plot_failure_closes_its_figure_and_restores_plotting_defaults(self) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure

        previous, figures = dict(plt.rcParams), plt.get_fignums()
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(Figure, "savefig", side_effect=OSError("full disk")),
        ):
            stem = Path(folder) / "figure"
            with self.assertRaisesRegex(ValueError, "no observations"):
                inspect_run._plot_history([], stem, tex=False, no_tex=True)
            with (
                patch("shutil.which", return_value=None),
                self.assertRaisesRegex(ValueError, "LaTeX"),
            ):
                inspect_run._plot_history([dict(time=0.0)], stem, tex=True, no_tex=False)
            with self.assertRaisesRegex(OSError, "full disk"):
                inspect_run._plot_history(
                    [dict(time=1.0, contact_sample_time=1.0)],
                    Path(folder) / "figure",
                    tex=False,
                    no_tex=True,
                )
        self.assertEqual(plt.get_fignums(), figures)
        self.assertEqual(dict(plt.rcParams), previous)

    def test_writer_nonfinite_observations_remain_inspectable_and_plottable(self) -> None:
        import matplotlib.pyplot as plt

        from imppy.output import _json_values

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "run_status.json").write_text(
                json.dumps(dict(status="COMPLETED_CHECKS_NOT_PASSED", energy=dict(passed=False)))
            )
            row = dict(
                time=1e-6,
                kinetic_energy_half_step=float("nan"),
                strain_energy=float("inf"),
                stored_contact_energy=float("-inf"),
                contact_sample_time=None,
            )
            (path / "history.jsonl").write_text(
                json.dumps(_json_values(row), allow_nan=False) + "\n"
            )
            figures = plt.get_fignums()
            for collect in (False, True):
                last, rows = inspect_run._read_history(path / "history.jsonl", collect=collect)
                if last is None or (kinetic := last["kinetic_energy_half_step"]) is None:
                    self.fail("Expected a recorded kinetic energy")
                self.assertTrue(np.isnan(kinetic))
                self.assertEqual(last["strain_energy"], float("inf"))
                self.assertEqual(last["stored_contact_energy"], float("-inf"))
                self.assertEqual(len(rows), int(collect))
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(
                    inspect_run.main([folder, "--plot", str(path / "figure"), "--no-tex"]), 0
                )
            self.assertIn("Energy account: False", output.getvalue())
            self.assertTrue(
                all(
                    (path / ("figure" + suffix)).stat().st_size > 100 for suffix in (".pdf", ".png")
                )
            )
            self.assertEqual(plt.get_fignums(), figures)


class FrozenInputTests(unittest.TestCase):
    def test_only_stored_instance_data_belongs_to_a_frozen_graph(self) -> None:
        marker = capture.NativeObject("unrelated cache")
        # Pickle stores a global function by name.
        with patch.object(captured_geometry, "cache", marker, create=True):
            payload, _ = capture.freeze(captured_geometry)
            capture.check_no_native(capture.thaw(payload))

        class Proxy:
            __slots__ = ("item",)
            item: object

            def __getattr__(self, name: str) -> object:
                raise AssertionError(f"unexpected proxy lookup of {name}")

        proxy = Proxy()
        capture.check_no_native(proxy)
        proxy.item = None
        capture.check_no_native(proxy)
        with self.assertRaisesRegex(TypeError, "no canonical form"):
            capture.digest([np.ones(2), object()])
        proxy.item = marker
        with self.assertRaisesRegex(ValueError, "dropped native object"):
            capture.check_no_native(proxy)

    def test_native_placeholders_in_actual_slots_are_detected_without_properties(self) -> None:
        marker = capture.NativeObject("test cache")
        for slots, name in (("payload", "payload"), (("__payload",), "_Holder__payload")):
            holder = type(
                "Holder",
                (),
                {"__slots__": slots, "unrelated": property(lambda obj: self.fail("property read"))},
            )()
            setattr(holder, name, marker)
            with (
                self.subTest(slots=slots),
                self.assertRaisesRegex(ValueError, "dropped native object"),
            ):
                capture.check_no_native(holder)
        parent: Any = type("Parent", (), {"__slots__": "payload"})
        child = type("Child", (parent,), {"__slots__": "payload"})
        holder = child()
        parent.payload.__set__(holder, marker)
        holder.payload = None
        self.assertTrue(capture._contains_native(holder))

    def test_nested_record_arrays_scalars_and_cycles_are_traversed_read_only(self) -> None:
        marker = capture.NativeObject("test cache")
        data = np.empty(2, dtype=[("numeric", "f8"), ("nested", [("payload", "O", (2,))])])
        data["numeric"] = [1.0, 2.0]
        data["nested"]["payload"][:] = None
        data["nested"]["payload"][1, 1] = marker
        for value in (data, data[1], {"key": data}, np.array(marker, dtype=object)):
            with self.subTest(kind=type(value).__name__):
                self.assertTrue(capture._contains_native(value))
        self.assertIs(data["nested"]["payload"][1, 1], marker)
        data["nested"]["payload"][1, 1] = None
        self.assertFalse(capture._contains_native(data))
        scalar = np.array([(marker,)], dtype=[("payload", "O")])[0]
        self.assertTrue(capture._contains_native(scalar))
        capture.check_no_native(np.int64(3))
        cycle = np.empty(1, dtype=object)
        cycle[0] = cycle
        self.assertFalse(capture._contains_native(cycle))


class ContactCaptureTests(unittest.TestCase):
    def test_surface_distance_limits(self) -> None:
        from imppy.contact.nts import isolated_geometry_stats
        from imppy.tools import contact_surface_witness as witness

        # Two parallel squares. Only the upper one lies within the cap.
        xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
        coords = np.column_stack((np.tile(xy, (2, 1)), np.repeat([0.0, 1.0], 4)))
        x = np.array([0.5, 0.5, 1.25])
        loops: list[tuple[int, ...]] = [(0, 1, 2, 3), (4, 5, 6, 7)]
        kernels = python_kernels()
        shadow = tuple((face, i) for i, face in enumerate(loops))
        result = isolated_geometry_stats(
            lambda: witness.shadow_d2(shadow, coords, x, 0.25, kernels=kernels)
        )
        self.assertEqual(result, 0.25**2)
        bounds: list[float] = []
        answer = isolated_geometry_stats(
            lambda: witness.surface_bounds(
                loops, coords, x, 0.25, kernels=kernels, with_face=True, face_bounds=bounds
            )
        )
        self.assertEqual(answer, (result, min(bounds), 0, 0, 1))
        np.testing.assert_allclose(bounds, [1.25, 0.25], rtol=1e-6)
        invalid = replace(kernels, face_closest_eval=Mock(return_value=(None,) * 6 + (np.nan,)))
        with self.assertRaisesRegex(ValueError, "invalid surface"):
            witness.surface_d2(loops, coords, x, 0.25, kernels=invalid)

    def test_capture_file_round_trips_and_reuses_completed_frozen_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            arrays = dict(
                values=np.arange(12).reshape(4, 3),
                flag=np.array([True]),
                name=np.array(["capture"]),
            )
            capture.write_dump(path / "capture.npz", arrays)
            loaded = capture.load_dump(path / "capture.npz")
            self.assertEqual(loaded.keys(), arrays.keys())
            for name, value in loaded.items():
                np.testing.assert_array_equal(value, arrays[name])
            blob, _ = capture.freeze({"values": [1.0, 2.0, 3.0]})
            name, digest = capture.write_frozen(folder, blob)
            self.assertEqual(digest, hashlib.sha256(blob).hexdigest())
            self.assertEqual(capture.thaw(Path(name).read_bytes()), {"values": [1.0, 2.0, 3.0]})
            with patch.object(
                capture.gzip, "compress", side_effect=AssertionError("recompressed existing data")
            ):
                self.assertEqual(capture.write_frozen(folder, blob), (name, digest))
            self.assertEqual(list(path.glob(".tmp_*")), [])

    def test_partial_writes_and_compression_failures_remove_staging_files(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            final = path / "capture.npz"
            final.write_bytes(b"previous capture")
            with self.assertRaisesRegex(ValueError, "allow_pickle"):
                capture.write_dump(final, {"invalid": np.array([None], dtype=object)})
            self.assertEqual(final.read_bytes(), b"previous capture")
            self.assertEqual(list(path.glob(".tmp_*")), [])

            def partial_write(name: str, **arrays: Any) -> NoReturn:
                Path(name).write_bytes(b"incomplete")
                raise OSError("disk write failed")

            with (
                patch.object(capture.np, "savez_compressed", side_effect=partial_write),
                self.assertRaisesRegex(OSError, "disk write failed"),
            ):
                capture.write_dump(final, {})
            self.assertEqual(final.read_bytes(), b"previous capture")
            for error in (MemoryError("compression failed"), KeyboardInterrupt()):
                with (
                    patch.object(capture.gzip, "compress", side_effect=error),
                    self.assertRaises(type(error)),
                ):
                    capture.write_frozen(folder, b"new frozen input")
                self.assertEqual(list(path.glob(".tmp_*")), [])
            self.assertEqual(list(path.glob("capture_frozen_*")), [])

    def test_failed_publication_preserves_completed_files_and_removes_staging(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            final = path / "capture.npz"
            final.write_bytes(b"previous capture")
            shared, _ = capture.write_frozen(folder, b"completed shared input")
            previous = Path(shared).read_bytes()
            with patch.object(capture.os, "replace", side_effect=OSError("rename failed")):
                for write in (
                    lambda: capture.write_dump(final, {"values": np.arange(3)}),
                    lambda: capture.write_frozen(folder, b"new frozen input"),
                ):
                    with self.assertRaisesRegex(OSError, "rename failed"):
                        write()
                    self.assertEqual(list(path.glob(".tmp_*")), [])
            self.assertEqual(final.read_bytes(), b"previous capture")
            self.assertEqual(Path(shared).read_bytes(), previous)
            self.assertEqual(len(list(path.glob("capture_frozen_*"))), 1)

    def test_cleanup_error_does_not_replace_the_original_failure(self) -> None:
        with tempfile.TemporaryDirectory() as folder:

            def partial_write(name: str, **arrays: Any) -> NoReturn:
                Path(name).write_bytes(b"incomplete")
                raise OSError("original write failure")

            with (
                patch.object(capture.np, "savez_compressed", side_effect=partial_write),
                patch.object(capture.os, "unlink", side_effect=PermissionError("cleanup denied")),
                self.assertRaisesRegex(OSError, "original write failure"),
            ):
                capture.write_dump(Path(folder) / "capture.npz", {})

    def test_all_nodes_share_geometry_only_within_the_captured_evaluation(self) -> None:
        data, kernels = captured_geometry(), python_kernels()
        prepare = Mock(wraps=kernels.forward_owner_geometry)
        kernels = replace(kernels, forward_owner_geometry=prepare)
        parameters = capture.witness_parameters(data)
        combined = capture.witness(data, kernels, parameters)
        self.assertEqual(prepare.call_count, 1)
        for i, (node, body) in enumerate(zip(data["nodes"], data["nodes_pass"])):
            if body < 0:
                continue
            independent = capture.node_witness(data, int(node), int(body), kernels, parameters)
            for name, value in independent.items():
                np.testing.assert_array_equal(combined[f"w{i}_{name}"], value)
        before = prepare.call_count
        data["x"] = data["x"].copy()
        data["x"][8:, 2] += 0.02
        capture.witness(data, kernels, parameters)
        self.assertEqual(prepare.call_count, before + 1)

    def test_failed_writes_do_not_count_as_written_captures(self) -> None:
        from imppy.contact.record import ContactRecord
        from imppy.contact.runtime import ContactRuntime

        runtime = ContactRuntime.__new__(ContactRuntime)
        runtime.record = ContactRecord("/unused", 0)
        runtime.record.consumed = 2
        observer = CaptureObserver(runtime)
        with (
            patch.object(capture, "write_frozen", return_value=("frozen", "digest")),
            patch.object(capture, "write_dump", side_effect=OSError("full disk")) as write,
        ):
            result = observer._capture_guard(
                4, "write", lambda: observer._write_capture(4, {}, b"", False)
            )
        write.assert_called_once()
        self.assertIsNone(result)
        self.assertIn("full disk", observer.capture_log["failed"][0][2])
        self.assertEqual(observer.capture_log["written"], [])
        self.assertEqual(observer.capture_log["failed"][0][:2], [4, "write"])


class CompanionTests(unittest.TestCase):
    def test_native_loader_reports_unavailable_services(self) -> None:
        from imppy.constitutive import kernels as material
        from imppy.contact import kernels as contact
        from imppy.regncontrol import kernels as control

        # A valid artifact may still fail dynamic loading on this host.
        for domain in (material, contact, control):
            with patch.object(domain, "importlib") as modules:
                missing = ImportError("missing dependency")
                modules.import_module.side_effect = missing
                with self.assertRaisesRegex(RuntimeError, "make native") as caught:
                    domain.cpp_kernels()
                self.assertIs(caught.exception.__cause__, missing)
                modules.import_module.side_effect = None
                modules.import_module.return_value = SimpleNamespace(SOURCE_SHA256="obsolete")
                with self.assertRaisesRegex(RuntimeError, "(?i)stale"):
                    domain.cpp_kernels()
        with self.assertRaisesRegex(RuntimeError, "geometry services"):
            contact._geometry_services(ModuleType("incomplete"))
        with self.assertRaisesRegex(RuntimeError, "Incomplete regncontrol"):
            control._native_impulse(ModuleType("incomplete"))
        ext = ModuleType("local_only")
        with patch.object(control, "_CPP_COMPANIONS", ()):
            with self.assertRaisesRegex(RuntimeError, "unavailable isolated"):
                control._check_companion_artifacts(ext, "")
            with patch.object(ext, "coarse_worker_supported", False, create=True):
                control._check_companion_artifacts(ext, "")
            with self.assertRaisesRegex(ValueError, "persistent coarse worker"):
                control.cpp_kernels(persistent_coarse_worker=True)

    def test_companion_identity_at_build_and_load(self) -> None:
        from imppy.cpp._native_layout import package_directory
        from imppy.regncontrol import kernels
        from imppy.tools import native_build_policy as policy

        stamp = "a" * 64
        names = policy.REGNCONTROL_COMPANIONS
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(kernels, "_CPP_COMPANIONS", names),
        ):
            root = Path(folder).resolve()
            source = root / "imppy/regncontrol"
            directory = package_directory(source / "cpp")
            directory.mkdir(parents=True)
            binary = directory / "module.so"
            binary.write_bytes(b"extension")
            extension = ModuleType("test_extension")
            extension.__file__ = str(binary)
            owner = SimpleNamespace(
                __file__=source / "kernels.py",
                cpp_source_sha256=lambda: stamp,
                _CPP_COMPANIONS=names,
            )
            for name in names:
                path = directory / name
                path.write_bytes(name.encode())
                path.chmod(0o700)

            with (
                patch.object(policy, "importlib") as modules,
                patch.object(policy.subprocess, "run") as query,
                patch.object(extension, "SOURCE_SHA256", stamp, create=True),
            ):
                modules.import_module.side_effect = [owner, extension] * 2
                query.return_value.stdout = "old"
                with self.assertRaisesRegex(ValueError, "stale companion"):
                    policy.artifact_record(root, "regncontrol")
                query.return_value.stdout = stamp
                _, record = policy.artifact_record(root, "regncontrol")
            manifest = directory / "build_manifest.json"
            manifest.write_text(json.dumps(record))
            kernels._check_companion_artifacts(extension, stamp)
            with (
                patch.object(extension, "__file__", None),
                self.assertRaisesRegex(RuntimeError, "no binary path"),
            ):
                kernels._check_companion_artifacts(extension, stamp)
            for key, value, reason in (
                ("domain", "wrong", "stale build"),
                ("companions", [], "incomplete companion"),
            ):
                manifest.write_text(json.dumps({**record, key: value}))
                with self.assertRaisesRegex(RuntimeError, "rebuild") as failure:
                    kernels._check_companion_artifacts(extension, stamp)
                self.assertIn(reason, str(failure.exception.__cause__))
            manifest.write_text(json.dumps(record))
            worker = directory / names[0]
            for change, reason in (
                (lambda: worker.write_bytes(b"changed"), "stale companion"),
                (worker.unlink, "missing/non-executable"),
            ):
                change()
                with self.assertRaisesRegex(RuntimeError, "rebuild") as failure:
                    kernels._check_companion_artifacts(extension, stamp)
                self.assertIn(reason, str(failure.exception.__cause__))


class ThreadCheckTests(unittest.TestCase):
    def test_native_thread_report(self) -> None:
        stream = StringIO()
        with redirect_stderr(stream), self.assertRaises(SystemExit) as usage:
            check_native_threads.main(["--threads", "1"])
        self.assertEqual(usage.exception.code, 2)
        self.assertIn("CPU affinity", stream.getvalue())
        if len(check_native_threads.process_affinity()) < 2 or os.getenv("OMP_THREAD_LIMIT") == "1":
            self.skipTest("the parallel check needs two allowed CPUs and threads")
        with patch.dict("os.environ"), redirect_stdout(StringIO()) as output:
            self.assertEqual(check_native_threads.main(["--threads", "2"]), 0)
        rows = json.loads(output.getvalue())["checks"]
        self.assertCountEqual(
            [row["domain"] for row in rows], ["constitutive", "regncontrol", "contact"]
        )
        for row in rows:
            self.assertEqual(row["thread_counts"], [1, 2])
            self.assertIs(row["passed"], True)
            self.assertGreater(row["lanes"], 0)

    def test_broadcastable_wrong_result_shapes_are_rejected(self) -> None:
        for domain in ("constitutive", "regncontrol", "contact"):
            method, _, expectations = check_native_threads._prepare_check(domain, 8)
            # Keep the correct numbers; only add a broadcastable wrong
            # shape.
            values = tuple(np.asarray(item[0])[None, ...] for item in expectations)
            result = values[0] if domain == "constitutive" else values
            extension = SimpleNamespace(set_threads=Mock(), **{method: Mock(return_value=result)})
            with (
                self.subTest(domain=domain),
                self.assertRaisesRegex(RuntimeError, "returned shape"),
            ):
                check_native_threads._check_family(extension, domain, 2, 8)
            self.assertEqual(extension.set_threads.call_args.args, (1,))

    def test_incomplete_native_results_fail_and_restore_one_thread(self) -> None:
        extension = SimpleNamespace(set_threads=Mock(), cell_jacobians=lambda *args: (np.ones(8),))
        with self.assertRaisesRegex(ValueError, "unexpected number"):
            check_native_threads._check_family(extension, "regncontrol", 2, 8)
        self.assertEqual(extension.set_threads.call_args.args, (1,))
