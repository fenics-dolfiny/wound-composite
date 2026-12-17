"""Workspace admission and memory reporting from synthetic node records."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import pytest

from imppy.mpi import execution
from imppy.regncontrol import allocation
from imppy.reporting import memory_report as memory

_MIB = 1024**2
_NODE = {"SLURM_JOB_ID": "73", "SLURM_MEM_PER_NODE": "1536"}
_CPU = {"SLURM_JOB_ID": "73", "SLURM_MEM_PER_CPU": "384", "SLURM_CPUS_ON_NODE": "4"}


def _tree(root: Path, legacy: bool = False) -> Path:
    """Place a tighter memory limit on the parent of the running task."""
    membership = "3:cpu,memory:/job/task" if legacy else "0::/job/task"
    proc = root / "self"
    proc.mkdir()
    (proc / "cgroup").write_text(f"2:cpuset:/job\n{membership}\n")
    controller = root / "memory" if legacy else root
    name = "memory.limit_in_bytes" if legacy else "memory.max"
    task = controller / "job/task"
    task.mkdir(parents=True)
    (controller / name).write_text(str(2048 * _MIB) if legacy else "max")
    (task.parent / name).write_text(str(1200 * _MIB))
    limit = task / name
    limit.write_text(str(1400 * _MIB))
    return limit


@pytest.mark.parametrize("legacy", [True, False], ids=["v1", "v2"])
def test_reported_node_memory(tmp_path: Path, legacy: bool) -> None:
    read = partial(memory.node_memory, proc=str(tmp_path), cgroup_root=str(tmp_path))
    assert read({}) == (None, "unavailable")
    (tmp_path / "meminfo").write_text("MemTotal: 4194304 kB\n")
    assert read({"SLURM_MEM_PER_NODE": "nan"}) == (4096, "MemTotal")
    leaf = _tree(tmp_path, legacy)
    # Reporting prefers Slurm. The workspace uses the tighter bound.
    assert read(_NODE | _CPU) == (1536, "SLURM_MEM_PER_NODE")
    assert read(_CPU) == (1536, "SLURM_MEM_PER_CPU x SLURM_CPUS_ON_NODE")
    assert read({}) == (1400 if legacy else 1200, "memory cgroup limit")
    leaf.unlink()
    assert read({}) == ((4096, "MemTotal") if legacy else (1200, "memory cgroup limit"))


def test_incomplete_rank_memory(tmp_path: Path) -> None:
    status = tmp_path / "status"
    status.write_text("VmRSS: 2048 kB\nVmHWM: 4096 kB\n")
    with (
        patch.object(memory, "read_status", partial(memory.read_status, str(status))),
        patch.object(memory, "node_memory", return_value=(1536, "SLURM_MEM_PER_NODE")),
    ):
        sample = memory.RunMemory()
        status.write_text("VmRSS: 3072 kB\n")
        rank = sample.finish(7)
    assert rank["startup_vmhwm_mb"] == 4 and rank["vmhwm_mb"] is None
    sibling = rank.copy()
    sibling.update(
        m_node_mb=4096, m_node_source="MemTotal", vmhwm_mb=6, vmrss_mb=5, growth_vmrss_mb=3
    )
    result = memory.evaluate([rank, sibling])
    (node,) = result["nodes"]
    assert node["startup_vmrss_sum_mb"] == 4
    assert node["vmrss_sum_mb"] == 8 and node["growth_vmrss_sum_mb"] == 4
    assert node["m_node_mb"] is None and node["m_node_source"] == "mixed sources"
    assert node["vmhwm_sum_mb"] is None and "sum of process VmHWM n/a" in result["line"]


def _bytes(root: Path, env: dict[str, str]) -> int | None:
    return allocation.allocation_bytes(env, str(root), str(root))


@pytest.mark.parametrize("legacy", [True, False], ids=["v1", "v2"])
@pytest.mark.parametrize("env", [_NODE, _CPU, _NODE | _CPU], ids=["node", "cpu", "both"])
def test_most_restrictive_limit(tmp_path: Path, legacy: bool, env: dict[str, str]) -> None:
    limit = _tree(tmp_path, legacy)
    assert _bytes(tmp_path, env) == 1200 * _MIB
    limit.write_text(str(800 * _MIB + 1))
    assert _bytes(tmp_path, env) == 800 * _MIB + 1
    limit.write_text(str(1800 * _MIB))
    (limit.parent.parent / limit.name).write_text(str(1900 * _MIB))
    assert _bytes(tmp_path, env) == 1536 * _MIB
    limit.write_text("max")
    assert _bytes(tmp_path, env) == (None if legacy else 1536 * _MIB)
    limit.unlink()
    assert _bytes(tmp_path, env) is None


@pytest.mark.parametrize(
    "env",
    [
        {"SLURM_MEM_PER_NODE": "4096"},
        {"SLURM_JOB_ID": "73"},
        _NODE | {"SLURM_JOB_ID": "0"},
        _NODE | {"SLURM_MEM_PER_NODE": "-2"},
        _NODE | {"SLURM_MEM_PER_NODE": "1536M"},
        _NODE | {"SLURM_MEM_PER_NODE": str(2**44)},
        _CPU | {"SLURM_CPUS_ON_NODE": "0"},
        _CPU | {"SLURM_CPUS_ON_NODE": str(2**64)},
        _CPU | {"SLURM_MEM_PER_CPU": "-1"},
        _CPU | {"SLURM_MEM_PER_NODE": "1537"},
        _NODE | {"SLURM_MEM_PER_CPU": "384"},
    ],
)
def test_unverified_allocation(tmp_path: Path, env: dict[str, str]) -> None:
    _tree(tmp_path)
    assert _bytes(tmp_path, env) is None


@pytest.mark.parametrize(
    "record",
    [
        "bad",
        "1:cpu:/job",
        "0::job/task",
        "0::/job/../job/task",
        "0::/job/task\n3:memory:/job/task",
    ],
)
def test_unverified_membership(tmp_path: Path, record: str) -> None:
    _tree(tmp_path)
    (tmp_path / "self/cgroup").write_text(record)
    assert _bytes(tmp_path, _NODE) is None


@pytest.mark.parametrize("value", ["", "0", "nan", "-1", "1.5"])
def test_bad_limit_on_ancestor(tmp_path: Path, value: str) -> None:
    leaf = _tree(tmp_path)
    (leaf.parent.parent / leaf.name).write_text(value)
    assert _bytes(tmp_path, _NODE) is None


@pytest.mark.parametrize(
    ("verified", "memory", "ranks", "page", "mib"),
    [
        (False, 4096 * _MIB, 2, 4096, 64),
        (True, None, 2, 4096, 64),
        (True, 4096 * _MIB, True, 4096, 64),
        (True, 4096 * _MIB, 0, 4096, 64),
        (True, 4096 * _MIB, 2, 0, 64),
        (True, 256 * _MIB, 4, 4096, 64),
        (True, 4096 * _MIB, 1, 4096, 512),
        (True, 1200 * _MIB + 8 * 4095, 2, 4096, 150),
        (True, 1200 * _MIB, 3, 65536, 100),
    ],
)
def test_budget_per_verified_rank(
    verified: bool, memory: int | None, ranks: int, page: int, mib: int
) -> None:
    # Quarter of node memory per rank, rounded down to a whole page.
    with (
        patch.multiple(
            execution,
            NODE_LOCAL_RANKS_VERIFIED=verified,
            NODE_MEMORY_ALLOCATION_BYTES=memory,
            NODE_LOCAL_RANKS=ranks,
        ),
        patch.object(allocation.mmap, "PAGESIZE", page),
    ):
        assert allocation.allocation_workspace_bytes() == mib * _MIB
