#!/usr/bin/env python3
"""Small one/multiple-thread coupons for all three native families."""

import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Protocol

    import numpy as np
    import numpy.typing as npt

    class _ThreadedExtension(Protocol):
        set_threads: Callable[[int], None]


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from imppy.mpi._platform import process_affinity, process_thread_count
from imppy.tools.install_native import require_serial_process


def _prepare_check(
    domain: str, count: int
) -> "tuple[str, tuple[float | npt.NDArray[np.float64], ...], tuple[tuple[Any, ...], ...]]":
    """Prepare immutable inputs and analytic expectations per family."""
    import numpy as np

    eps = np.finfo(float).eps
    if domain == "constitutive":
        increment = np.geomspace(1e-8, 1.0, count)
        reference = np.geomspace(0.5, 2.0, count)
        expected = np.maximum(np.log(increment / 1e-6 / reference), 0.0)
        allowance = (
            64
            * eps
            * (1 + np.abs(np.log(increment)) + abs(np.log(1e-6)) + np.abs(np.log(reference)))
        )
        return (
            "jc_ln_rate",
            (increment, 1e-6, reference),
            ((expected, allowance, domain, (count,)),),
        )
    if domain == "regncontrol":
        height = np.linspace(0.125, 1.0, count)
        reference = np.tile(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], (count, 1, 1)
        )
        current = reference.copy()
        current[:, 3, 2] = height
        points = np.full((count, 3), 0.25)
        expected = np.zeros((count, 4, 3))
        expected[:, 0, :] = np.column_stack((-height, -height, -np.ones(count)))
        expected[:, 1, 0] = height
        expected[:, 2, 1] = height
        expected[:, 3, 2] = 1.0
        return (
            "cell_jacobians",
            (reference, current, points),
            (
                (height, 64 * eps, domain + " determinant ratio", (count,)),
                (expected, 64 * eps, domain + " determinant gradient", (count, 4, 3)),
            ),
        )
    points = np.tile(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], (count, 1, 1)
    )
    checks = tuple(
        (expected, 64 * eps, domain, shape)
        for expected, shape in (
            ([0.5, 0.5, 0.0], (count, 3)),
            ([0.0, 0.0, 1.0], (count, 3)),
            (1.0, (count,)),
            (2.0, (count,)),
        )
    )
    return "face_group_geometry", (points,), checks


def _check(
    value: "npt.ArrayLike",
    expected: "npt.ArrayLike",
    allowance: "npt.ArrayLike",
    label: str,
    *,
    shape: tuple[int, ...] | None = None,
) -> None:
    import numpy as np

    value = np.asarray(value)
    if shape is not None and value.shape != shape:
        raise RuntimeError(f"{label} returned shape {value.shape}; expected {shape}")
    if not np.all(np.isfinite(value)) or np.any(np.abs(value - expected) > allowance):
        raise RuntimeError(label + " exceeded its numerical allowance")


def _require_openmp_team(domain: str, threads: int) -> None:
    """Check all OpenMP runtimes after loading the family's extension."""
    import ctypes

    from threadpoolctl import threadpool_info

    runtimes = [pool for pool in threadpool_info() if pool["user_api"] == "openmp"]
    if not runtimes:
        raise RuntimeError("no OpenMP runtime found for " + domain)
    for pool in runtimes:
        runtime = ctypes.CDLL(pool["filepath"])
        if (
            runtime.omp_get_dynamic()
            or runtime.omp_get_max_active_levels() < 1
            or runtime.omp_get_thread_limit() < threads
        ):
            raise RuntimeError("OpenMP runtime settings would restrict the requested team")


def _check_family(extension: "_ThreadedExtension", domain: str, threads: int, count: int) -> None:
    """Compare single-thread and requested-team results on equal inputs."""
    import numpy as np

    eps = np.finfo(float).eps
    results = []
    try:
        method, arguments, expectations = _prepare_check(domain, count)
        evaluate = getattr(extension, method)
        for team in (1, threads):
            extension.set_threads(team)
            values = evaluate(*arguments)
            if domain == "constitutive":
                values = (values,)
            if len(values) != len(expectations):
                raise ValueError(domain + ": unexpected number of native results")
            for value, (expected, allowance, label, shape) in zip(values, expectations):
                _check(value, expected, allowance, label, shape=shape)
            results.append(values)
        for single, parallel in zip(*results):
            _check(parallel, single, 64 * eps * (1 + np.abs(single)), domain + " thread comparison")
    finally:
        extension.set_threads(1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--threads", type=int, default=4, help="parallel team size; needs that many allowed CPUs"
    )
    args = parser.parse_args(argv)
    require_serial_process(parser, "run once outside mpirun with a multi-core allocation")
    if args.threads < 2 or args.threads > len(process_affinity()):
        parser.error("--threads must be at least 2 and fit the current CPU affinity")
    # Set before numerical/OpenMP imports. Coupons have independent lanes
    # above the parallel thresholds; this is not a throughput benchmark.
    os.environ["OMP_DYNAMIC"] = "FALSE"
    from threadpoolctl import threadpool_limits

    count = 32768
    checks = []

    with threadpool_limits(limits=1, user_api="blas"):
        for domain in ("constitutive", "regncontrol", "contact"):
            owner = importlib.import_module("imppy." + domain + ".kernels")
            owner.cpp_kernels(1)
            extension = importlib.import_module(owner._CPP_MODULE)
            _require_openmp_team(domain, args.threads)
            _check_family(extension, domain, args.threads, count)
            checks.append(
                dict(
                    domain=domain,
                    lanes=count,
                    thread_counts=[1, args.threads],
                    passed=True,
                    process_threads=process_thread_count(),
                )
            )
    print(
        json.dumps(
            dict(
                checks=checks,
                scope="representative parallel loops; not exhaustive or a scaling benchmark",
            )
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
