"""Bounded readiness checks without reader threads or pipe waits."""

import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any

ROOT = Path(__file__).resolve().parents[2]


def _wait_for_line(process: subprocess.Popen[Any], output: IO[str], *, timeout: float) -> str:
    """Poll a separately opened log file for its first complete line."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        output.seek(0)
        line = output.readline(4096)
        if line.endswith("\n"):
            return line.strip()
        if process.poll() is not None:
            raise AssertionError(f"child exited before readiness: {line!r}")
        time.sleep(0.02)
    raise AssertionError("child did not report readiness before the deadline")


@contextmanager
def owner_process(
    log: Path, program: str, *args: str, ready_timeout: float, exit_timeout: float
) -> Iterator[tuple[subprocess.Popen[str], str]]:
    """Keep stdin open until the test kills the owner.

    Separate file handles avoid shared offsets and inherited pipe waits.
    """
    with log.open("w") as capture, log.open() as output:
        child = subprocess.Popen(
            [sys.executable, "-B", "-c", program, *args],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=capture,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            yield child, _wait_for_line(child, output, timeout=ready_timeout)
        finally:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=exit_timeout)
            assert child.stdin is not None
            child.stdin.close()
