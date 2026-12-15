"""Factual process-memory observations at startup and end of a run.

All quantities use MiB. VmHWM is each process's lifetime resident-memory
peak; its sum across ranks need not be a simultaneous node peak. Node
memory is the Slurm allocation when available, otherwise a finite cgroup
limit or MemTotal. The existing end-of-run gather carries the local
records; this module does not communicate, assess a collector policy, or
control simulation continuation.
"""

from __future__ import annotations

import math
import os
import socket
from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import NotRequired, TypedDict, TypeGuard

    _Sample = dict[str, float | str | None]

    class _MemoryRecord(TypedDict):
        schema: int
        units: str
        policy: float | str | None
        policy_source: float | str | None
        nodes: list[_Sample]
        per_rank: list[_Sample]
        line: NotRequired[str]


_CGROUP_UNLIMITED = 1 << 60


def read_status(path: str = "/proc/self/status") -> tuple[float, ...]:
    """(VmRSS, VmHWM) in MiB, NaN for a field or a file that is missing."""
    rss = hwm = math.nan
    try:
        with open(path) as stream:
            for line in stream:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) / 1024.0
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        pass
    return rss, hwm


def _positive(environ: Mapping[str, str], name: str) -> float | None:
    try:
        value = float(environ.get(name, ""))
    except ValueError:
        return None
    return value if math.isfinite(value) and value > 0 else None


def cgroup_limit_mb(proc: str = "/proc", cgroup_root: str = "/sys/fs/cgroup") -> float | None:
    """Visible positive memory-cgroup ceiling in MiB, or None when unknown.

    V1 reads memory.limit_in_bytes. V2 includes readable ancestor
    memory.max limits: an unlimited child does not override a finite
    parent. This is a shared hard ceiling, not free memory or a per-process
    reservation; hidden namespace ancestors cannot be inferred.
    """
    try:
        with open(os.path.join(proc, "self", "cgroup")) as stream:
            lines = stream.read().splitlines()
    except OSError:
        return None
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        if "memory" in parts[1].split(","):
            paths = [
                os.path.join(cgroup_root, "memory", parts[2].lstrip("/"), "memory.limit_in_bytes")
            ]
        elif parts[0] == "0" and parts[1] == "":
            root = os.path.abspath(cgroup_root)
            current = os.path.abspath(os.path.join(root, parts[2].lstrip("/")))
            if os.path.commonpath((root, current)) != root:
                continue
            paths = []
            while True:
                paths.append(os.path.join(current, "memory.max"))
                if current == root:
                    break
                current = os.path.dirname(current)
        else:
            continue
        limits = []
        for path in paths:
            try:
                with open(path) as stream:
                    text = stream.read().strip()
                limit = int(text)
            except (OSError, ValueError):
                continue
            if 0 < limit < _CGROUP_UNLIMITED:
                limits.append(limit)
        if limits:
            return min(limits) / 2.0**20
    return None


def mem_total_mb(proc: str = "/proc") -> float | None:
    try:
        with open(os.path.join(proc, "meminfo")) as stream:
            for line in stream:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        pass
    return None


def node_memory(
    environ: Mapping[str, str] | None = None,
    proc: str = "/proc",
    cgroup_root: str = "/sys/fs/cgroup",
) -> tuple[float | None, str]:
    """Return (M_node [MiB], source): Slurm, else cgroup, else MemTotal."""
    env = os.environ if environ is None else environ
    per_node = _positive(env, "SLURM_MEM_PER_NODE")
    if per_node is not None:
        return per_node, "SLURM_MEM_PER_NODE"
    per_cpu, cpus = _positive(env, "SLURM_MEM_PER_CPU"), _positive(env, "SLURM_CPUS_ON_NODE")
    if per_cpu is not None and cpus is not None:
        return per_cpu * cpus, "SLURM_MEM_PER_CPU x SLURM_CPUS_ON_NODE"
    limit = cgroup_limit_mb(proc, cgroup_root)
    if limit is not None:
        return limit, "memory cgroup limit"
    total = mem_total_mb(proc)
    if total is not None:
        return total, "MemTotal"
    return None, "unavailable"


def node_local_ranks() -> int:
    """Return R_node, the node-local rank count (1 when no census ran)."""
    from imppy.mpi import execution

    return int(getattr(execution, "NODE_LOCAL_RANKS", 1))


def _finite(value: object) -> TypeGuard[float]:
    return value is not None and isinstance(value, (int, float)) and math.isfinite(value)


class RunMemory:
    """One startup and one final read of this rank's resident memory."""

    __slots__ = ("_startup", "policy", "policy_source")

    def __init__(self, runtime: object = None) -> None:
        self.policy = getattr(runtime, "gc_policy", None)
        self.policy_source = getattr(runtime, "gc_policy_source", None)
        self._startup = read_status()

    def finish(self, final_step: int | None = None) -> _Sample:
        """Return local memory facts for the existing end-of-run gather."""
        rss, hwm = read_status()
        initial_rss, initial_hwm = self._startup
        m_node, source = node_memory()
        return dict(
            host=socket.gethostname(),
            policy=self.policy,
            policy_source=self.policy_source,
            m_node_mb=m_node if _finite(m_node) else None,
            m_node_source=source,
            r_node=node_local_ranks(),
            startup_vmrss_mb=initial_rss if _finite(initial_rss) else None,
            startup_vmhwm_mb=initial_hwm if _finite(initial_hwm) else None,
            vmrss_mb=rss if _finite(rss) else None,
            vmhwm_mb=hwm if _finite(hwm) else None,
            growth_vmrss_mb=rss - initial_rss if _finite(rss) and _finite(initial_rss) else None,
            growth_vmhwm_mb=hwm - initial_hwm if _finite(hwm) and _finite(initial_hwm) else None,
            final_step=None if final_step is None else int(final_step),
        )


def _sum_known(reports: list[_Sample], field: str) -> float | None:
    values = []
    for report in reports:
        value = report.get(field)
        if not _finite(value):
            return None
        values.append(value)
    return sum(values) if values else None


def evaluate(reports: list[_Sample]) -> _MemoryRecord:
    """Aggregate raw rank observations; assign no verdict or threshold."""
    ranks: list[_Sample] = [dict(report, rank=rank) for rank, report in enumerate(reports)]
    hosts: dict[float | str | None, list[_Sample]] = {}
    for report in ranks:
        hosts.setdefault(report.get("host"), []).append(report)
    nodes: list[_Sample] = []
    for host, members in hosts.items():
        allocations = {r.get("m_node_mb") for r in members}
        sources = {r.get("m_node_source") for r in members}
        nodes.append(
            dict(
                host=host,
                ranks=len(members),
                r_node=members[0].get("r_node"),
                m_node_mb=next(iter(allocations)) if len(allocations) == 1 else None,
                m_node_source=next(iter(sources)) if len(sources) == 1 else "mixed sources",
                startup_vmrss_sum_mb=_sum_known(members, "startup_vmrss_mb"),
                vmrss_sum_mb=_sum_known(members, "vmrss_mb"),
                vmhwm_sum_mb=_sum_known(members, "vmhwm_mb"),
                growth_vmrss_sum_mb=_sum_known(members, "growth_vmrss_mb"),
            )
        )
    record: _MemoryRecord = dict(
        schema=2,
        units="MiB",
        policy=reports[0].get("policy") if reports else None,
        policy_source=reports[0].get("policy_source") if reports else None,
        nodes=nodes,
        per_rank=ranks,
    )
    record["line"] = format_line(record)
    return record


def _fmt(value: object) -> str:
    return format(value, ".1f") if _finite(value) else "n/a"


def format_line(record: _MemoryRecord) -> str:
    """Summarize observed resident memory and its allocation source."""
    ranks, nodes = record["per_rank"], record["nodes"]
    parts = [
        f"[memory] gc_policy {record.get('policy')} ({record.get('policy_source')})",
        f"{len(ranks)} ranks on {len(nodes)} nodes",
        f"startup VmRSS {_fmt(_sum_known(ranks, 'startup_vmrss_mb'))} MiB",
        f"final VmRSS {_fmt(_sum_known(ranks, 'vmrss_mb'))} MiB",
        f"sum of process VmHWM {_fmt(_sum_known(ranks, 'vmhwm_mb'))} MiB",
        f"observed VmRSS growth {_fmt(_sum_known(ranks, 'growth_vmrss_mb'))} MiB",
    ]
    for node in nodes:
        parts.append(
            f"node {node['host']}: memory {_fmt(node['m_node_mb'])} MiB "
            f"({node['m_node_source']}), {node['r_node']} local ranks"
        )
    return "; ".join(parts)
