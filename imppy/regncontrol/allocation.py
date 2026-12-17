"""Startup-only allocation authority for bounded proposer workspace."""

import mmap
import os
from collections.abc import Mapping
from pathlib import Path

INPUT_BYTES = 64 * 1024 * 1024
MAX_WORKSPACE_BYTES = 512 * 1024 * 1024
_UINT64_MAX = (1 << 64) - 1


def _positive_integer(text: str | None) -> int | None:
    if not isinstance(text, str) or not text or any(c < "0" or c > "9" for c in text):
        return None
    value = int(text)
    return value if 0 < value <= _UINT64_MAX else None


def allocation_bytes(
    environ: Mapping[str, str] | None = None,
    proc: str = "/proc",
    cgroup_root: str = "/sys/fs/cgroup",
) -> int | None:
    """Return the Slurm allocation, clamped by each memory-cgroup ancestor.

    Missing, malformed or inconsistent authority declines enlargement.
    Neither physical MemTotal nor an unverified serial rank count is an
    allocation.
    """
    env = os.environ if environ is None else environ
    try:
        if _positive_integer(env.get("SLURM_JOB_ID")) is None:
            return None
        node = _positive_integer(env.get("SLURM_MEM_PER_NODE"))
        per_cpu = _positive_integer(env.get("SLURM_MEM_PER_CPU"))
        cpus = _positive_integer(env.get("SLURM_CPUS_ON_NODE"))
        if "SLURM_MEM_PER_NODE" in env and node is None:
            return None
        if "SLURM_MEM_PER_CPU" in env and (per_cpu is None or cpus is None):
            return None
        by_cpu = per_cpu * cpus if per_cpu is not None and cpus is not None else None
        if node is not None and by_cpu is not None and node != by_cpu:
            return None
        megabytes = node if node is not None else by_cpu
        if megabytes is None or not 0 < megabytes <= _UINT64_MAX // (1024 * 1024):
            return None
        allocation = megabytes * 1024 * 1024
        memberships = []
        for line in (Path(proc) / "self/cgroup").read_text().splitlines():
            parts = line.split(":", 2)
            if len(parts) != 3:
                return None
            if "memory" in parts[1].split(","):
                memberships.append(
                    (Path(cgroup_root) / "memory", parts[2], "memory.limit_in_bytes")
                )
            elif parts[:2] == ["0", ""]:
                memberships.append((Path(cgroup_root), parts[2], "memory.max"))
        if len(memberships) != 1:
            return None
        root, relative, filename = memberships[0]
        if not relative.startswith("/") or ".." in Path(relative).parts:
            return None
        root = root.resolve()
        current = (root / relative.lstrip("/")).resolve()
        if current != root and root not in current.parents:
            return None
        while True:
            text = (current / filename).read_text().strip()
            if text != "max":
                limit = _positive_integer(text)
                if limit is None:
                    return None
                allocation = min(allocation, limit)
            elif filename != "memory.max":
                return None
            if current == root:
                break
            current = current.parent
        return allocation
    except (OSError, ValueError, OverflowError):
        return None


def allocation_workspace_bytes() -> int:
    """Capture a page-aligned budget from a successful startup census."""
    from imppy.mpi import execution

    if execution.NODE_LOCAL_RANKS_VERIFIED is not True:
        return INPUT_BYTES
    allocation, ranks = execution.NODE_MEMORY_ALLOCATION_BYTES, execution.NODE_LOCAL_RANKS
    if type(allocation) is not int or allocation <= 0 or type(ranks) is not int or ranks <= 0:
        return INPUT_BYTES
    try:
        page = mmap.PAGESIZE
        if type(page) is not int or page <= 0:
            return INPUT_BYTES
        budget = min(MAX_WORKSPACE_BYTES, allocation // (4 * ranks))
        budget -= budget % page
        return budget if budget >= INPUT_BYTES else INPUT_BYTES
    except (OSError, ValueError):
        return INPUT_BYTES
