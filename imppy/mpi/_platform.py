"""Process CPU placement without importing MPI or numerical libraries."""

import os


def process_thread_count() -> "int | None":
    """Count this process's OS threads, native workers included."""
    return len(os.listdir("/proc/self/task")) if os.path.isdir("/proc/self/task") else None


def process_affinity() -> "tuple[int, ...]":
    """Return the CPU identifiers this process may run on."""
    return tuple(sorted(os.sched_getaffinity(0)))
