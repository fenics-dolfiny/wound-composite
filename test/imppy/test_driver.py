"""Check published results from the CLI and the Python API example."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from _mesh_fixture import ROOT

from imppy import driver
from imppy.output import RunOutput
from imppy.solver import ExplicitSolver


def _invoke(output: Path, *options: str) -> int:
    case = ROOT / "demo/imppy/gmsh_dolfiny/plate_projectile"
    argv = [
        "--config",
        str(case.with_suffix(".json")),
        "--advanced-config",
        str(case.with_suffix(".advanced.json")),
        "--output",
        str(output),
        *options,
    ]
    with patch.dict(os.environ):
        for name in tuple(os.environ):
            if name.startswith("IMPY_"):
                del os.environ[name]
        return driver.main(argv)


def test_api_example(tmp_path: Path) -> None:
    output = tmp_path / "example"
    script = ROOT / "demo/imppy/gmsh_dolfiny/contact_api.py"
    subprocess.run(
        [sys.executable, "-B", "-P", script, "--output", output],
        cwd=tmp_path,
        env={k: v for k, v in os.environ.items() if not k.startswith("IMPY_")},
        check=True,
        timeout=120,
    )
    assert json.loads((output / "run_setup.json").read_text())["example"] == "contact_api"
    rows = (output / "history.jsonl").read_text().splitlines()
    assert json.loads(rows[-1])["time"] > 0
    assert (output / "impact.vtkhdf").stat().st_size > 0


def test_driver_completion(tmp_path: Path) -> None:
    output = tmp_path / "completed"
    before = signal.getsignal(signal.SIGTERM)
    assert _invoke(output) == 0
    assert signal.getsignal(signal.SIGTERM) == before
    status = json.loads((output / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    assert status["state_committed"] and status["state_available"]
    assert status["energy"]["passed"] and status["momentum"]["passed"]
    assert status["steps"] > 0
    assert Path(status["visualization"]).stat().st_size > 0
    rows = (output / "history.jsonl").read_text().splitlines()
    assert json.loads(rows[-1])["time"] == status["time"]
    assert json.loads((output / "run_setup.json").read_text())["material_regions"]


def test_driver_stop_before_first_step(tmp_path: Path) -> None:
    output = tmp_path / "interrupted"
    with pytest.raises(SystemExit) as stop:
        _invoke(output, "--wall-limit", "1e-12")
    assert stop.value.code == 124
    status = json.loads((output / "run_status.json").read_text())
    assert status["status"] == "ABORTED_INTERRUPTED"
    assert status["accepted_steps"] == status["steps"] == 0
    assert status["accepted_time"] == status["time"] == 0.0
    assert status["state_committed"] and status["state_available"]
    assert len((output / "history.jsonl").read_text().splitlines()) == 1


@pytest.mark.parametrize("fail_step", [False, True])
def test_driver_cleanup_after_accepted_step(tmp_path: Path, fail_step: bool) -> None:
    output = tmp_path / "failed"
    original = RunOutput.close
    primary = RuntimeError("step publication failed")
    cleanup = OSError("flush failed")

    def close(reports: RunOutput, *, accepted_state: bool = True) -> None:
        original(reports, accepted_state=accepted_state)
        raise cleanup

    with patch.object(RunOutput, "close", close), pytest.raises((RuntimeError, OSError)) as caught:
        if fail_step:
            with patch.object(RunOutput, "step", side_effect=primary):
                _invoke(output)
        else:
            _invoke(output)
    assert caught.value is (primary if fail_step else cleanup)
    status = json.loads((output / "run_status.json").read_text())
    assert status["output_error"] == "OSError: flush failed"
    if fail_step:
        assert status["status"] == "ABORTED_ERROR"
        assert status["accepted_steps"] == 1 and status["accepted_time"] > 0
        assert status["error"] == "RuntimeError: step publication failed"
    else:
        assert status["status"] == "ABORTED_OUTPUT"


def test_driver_rejects_input_before_publication(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "refused"
    for args in (("--maximum-dt", "nan"), ("--mesh", "m.msh", "--mesh-size", "1")):
        with pytest.raises(SystemExit) as bad_argument:
            _invoke(output, *args)
        assert bad_argument.value.code == 2 and args[0] in capsys.readouterr().err
    invalid = tmp_path / "invalid.json"
    invalid.write_text('{"time": {"t_end": -1}}')
    assert _invoke(output, "--config", str(invalid)) == 2
    assert "t_end" in capsys.readouterr().err
    with pytest.raises(RuntimeError, match="configuration rejected") as caught:
        _invoke(output, "--config", str(invalid), "--traceback")
    assert isinstance(caught.value.__cause__, ValueError)
    assert not output.exists()


@pytest.mark.parametrize("interrupt", [False, True])
def test_driver_suppresses_uncommitted_trial(tmp_path: Path, interrupt: bool) -> None:
    output = tmp_path / "invalidated"
    failure = KeyboardInterrupt() if interrupt else RuntimeError("material failed")
    with patch.object(ExplicitSolver, "_advance_material_state", side_effect=failure):
        with pytest.raises((KeyboardInterrupt, RuntimeError)) as caught:
            _invoke(output)
    if interrupt:
        assert caught.value is failure
    else:
        assert "material failed" in str(caught.value)
    status = json.loads((output / "run_status.json").read_text())
    assert status["status"] == ("ABORTED_INTERRUPTED" if interrupt else "ABORTED_ERROR")
    assert not status["state_committed"] and not status["state_available"]
    assert status["accepted_steps"] == 0 and status["attempted_step"] == 1
    assert status["attempted_time"] > status["accepted_time"] == 0
    assert status["momentum"]["passed"] is None and not status["contact_quality"]["checked"]
    assert len((output / "history.jsonl").read_text().splitlines()) == 1


def test_driver_graceful_stop_after_step(tmp_path: Path) -> None:
    output = tmp_path / "stopped"
    previous = signal.getsignal(signal.SIGTERM)
    step = RunOutput.step

    def stop_after_step(reports: RunOutput) -> None:
        step(reports)
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        handler(signal.SIGTERM, None)

    with patch.object(RunOutput, "step", stop_after_step), pytest.raises(SystemExit) as caught:
        _invoke(output)
    assert caught.value.code == 143 and signal.getsignal(signal.SIGTERM) == previous
    status = json.loads((output / "run_status.json").read_text())
    assert status["status"] == "ABORTED_INTERRUPTED"
    assert status["accepted_steps"] == status["steps"] == 1
    assert status["state_committed"] and status["state_available"]
    rows = (output / "history.jsonl").read_text().splitlines()
    assert len(rows) == 2 and json.loads(rows[-1])["time"] == status["accepted_time"]


@pytest.mark.parametrize("publication_fails", [False, True])
def test_driver_console_failure_keeps_first_error(tmp_path: Path, publication_fails: bool) -> None:
    output = tmp_path / "console"
    publish = driver._write_run_status

    def write(path: Path, status: dict[str, object]) -> None:
        if publication_fails and "console_error" in status:
            raise OSError("replacement blocked")
        publish(path, status)

    with (
        patch.object(driver, "_write_run_status", write),
        patch.object(driver, "_print_terminal_status", side_effect=OSError("console closed")),
        pytest.raises(RuntimeError, match="console closed"),
    ):
        _invoke(output, "--wall-limit", "1e-12")
    status = json.loads((output / "run_status.json").read_text())
    if publication_fails:
        assert status["status"] == "ABORTED_INTERRUPTED" and "console_error" not in status
    else:
        assert status["status"] == "ABORTED_OUTPUT" and "console closed" in status["console_error"]


def test_driver_dependency_and_allocation_errors(tmp_path: Path) -> None:
    from importlib.metadata import PackageNotFoundError, version

    def missing(name: str) -> str:
        if name == "dolfiny":
            raise PackageNotFoundError(name)
        return version(name)

    output = tmp_path / "unavailable"
    with patch("importlib.metadata.version", missing):
        with patch("dolfinx.has_petsc", True), pytest.raises(PackageNotFoundError, match="dolfiny"):
            _invoke(output)
        # Without PETSc the optional package is unnecessary. The
        # allocation check must still run before creating a directory.
        with (
            patch("dolfinx.has_petsc", False),
            patch("imppy.mpi.execution.cpu_allocation_error", return_value="no spare CPU"),
            pytest.raises(RuntimeError, match="no spare CPU"),
        ):
            _invoke(output)
    assert not output.exists()


def test_terminal_replace_failure_preserves_startup_marker(tmp_path: Path) -> None:
    output = tmp_path / "blocked"
    status = output / "run_status.json"
    original = Path.replace

    def replace(path: Path, target: Path) -> Path:
        if target == status and status.exists():
            raise OSError("status replacement denied")
        return original(path, target)

    with (
        patch.object(Path, "replace", replace),
        pytest.raises(RuntimeError, match="status replacement denied"),
    ):
        _invoke(output, "--wall-limit", "1e-12")
    assert json.loads(status.read_text())["status"] == "INITIALIZING"


def test_driver_setup_failure_preserves_cause(tmp_path: Path) -> None:
    from imppy.geometry.mesh import GmshMesh
    from imppy.reporting.monitoring import SimulationMonitor

    output = tmp_path / "startup"
    primary = OSError("cannot open results")
    close_mesh, close_monitor = GmshMesh.close, SimulationMonitor.close

    def fail_mesh(mesh: GmshMesh) -> None:
        close_mesh(mesh)
        raise OSError("failed to release mesh")

    def fail_monitor(monitor: SimulationMonitor) -> None:
        close_monitor(monitor)
        raise OSError("failed monitor close")

    with (
        patch.object(GmshMesh, "close", fail_mesh),
        patch.object(SimulationMonitor, "close", fail_monitor),
        patch.object(RunOutput, "__init__", side_effect=primary),
        patch.object(
            driver, "_record_numerical_diagnostics", side_effect=ValueError("momentum unavailable")
        ),
        patch.object(
            driver, "_record_run_assessments", side_effect=ValueError("assessment unavailable")
        ),
        pytest.raises(OSError) as caught,
    ):
        _invoke(output)
    assert caught.value is primary
    status = json.loads((output / "run_status.json").read_text())
    assert status["status"] == "ABORTED_ERROR" and "cannot open results" in status["error"]
    assert "momentum unavailable" in status["momentum_error"]
    assert "assessment unavailable" in status["status_preparation_error"]
    assert "failed to release mesh" in status["cleanup_error"]
    assert "failed monitor close" in status["output_error"]


def test_driver_cleanup_cascade_before_solver(tmp_path: Path) -> None:
    from collections.abc import Callable

    from mpi4py.MPI import Intracomm

    from imppy import output

    collective = output.collective_io
    failures = {
        "gc_cleanup_error": "garbage collector cleanup",
        "output_error": "monitor stream cleanup",
        "blas_cleanup_error": "native thread limits restoration",
        "stdout_cleanup_error": "CLI stdout restoration",
    }

    # Close real resources before injecting their reported errors.
    def close(
        comm: Intracomm | None, label: str, action: Callable[[], object], *, root_only: bool = False
    ) -> object:
        result = collective(comm, label, action, root_only=root_only)
        if label in failures.values():
            raise OSError(label)
        return result

    primary = RuntimeError("solver creation failed")
    with (
        patch.object(output, "collective_io", close),
        patch.object(ExplicitSolver, "__init__", side_effect=primary),
        pytest.raises(RuntimeError, match="solver creation failed") as caught,
    ):
        _invoke(tmp_path / "startup")
    assert caught.value is primary
    status = json.loads((tmp_path / "startup/run_status.json").read_text())
    assert status["status"] == "ABORTED_ERROR"
    for field, label in failures.items():
        assert status[field] == f"OSError: {label}"
