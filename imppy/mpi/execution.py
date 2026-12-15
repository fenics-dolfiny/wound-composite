"""Process bootstrap and shared execution services.

Importing this module does not start a run or set its execution thread
budget. The driver configures OpenMP and requests MPI FUNNELED before
runtime startup.
"""

import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from ._platform import process_affinity

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import TypeGuard

    import numpy.typing as npt
    from mpi4py.MPI import Intracomm

    from imppy.config import ParallelConfig

    _CoarseResult = str | tuple[Any, ...]
    _RankResources = tuple[tuple[int, ...], str, int, int, tuple[int, ...], int | None]

# the node-local rank count R_node, recorded from the startup census's own
# allgather (validate_mpi_resources; no call of its own): S = M_node
# / R_node in imppy/reporting/memory_report.py. 1 until a census runs, i.e.
# in serial.
NODE_LOCAL_RANKS = 1
NODE_LOCAL_RANKS_VERIFIED = False
NODE_MEMORY_ALLOCATION_BYTES = None


class CoarseProjectionService:
    """Bounded worker execution, independent of the constraint formulation.

    Callers supply numerical operators and the admitted workspace budget.
    Persistent-worker fallback remains native and process-wide. The service
    never accepts a physical iterate; the mechanics owner's KKT check does.
    """

    __slots__ = ("_paired", "_persistent", "_plain", "_workspace_bytes", "batch")
    accepts_optimizer_starts = True
    accepts_batched_optimizer_starts = True

    def __init__(
        self,
        plain: "Callable[..., _CoarseResult]",
        paired: "Callable[..., _CoarseResult]",
        batch: Callable[..., Any] | None = None,
        *,
        workspace_bytes: int,
        persistent: bool = False,
    ) -> None:
        self._plain, self._paired = plain, paired
        self._workspace_bytes = workspace_bytes
        self._persistent = bool(persistent)
        options = dict(workspace_bytes=self._workspace_bytes)
        if self._persistent:
            options["persistent"] = True
        self.batch = partial(batch, **options) if batch is not None else None

    def __call__(self, *args: "int | npt.NDArray[Any]", **kwargs: object) -> "_CoarseResult":
        if self._persistent:
            return self._plain(
                *args, workspace_bytes=self._workspace_bytes, persistent=True, **kwargs
            )
        return self._plain(*args, workspace_bytes=self._workspace_bytes, **kwargs)

    def with_dual(self, *args: "int | npt.NDArray[Any]", **kwargs: object) -> "_CoarseResult":
        if self._persistent:
            return self._paired(
                *args, workspace_bytes=self._workspace_bytes, persistent=True, **kwargs
            )
        return self._paired(*args, workspace_bytes=self._workspace_bytes, **kwargs)


def is_bounded_coarse_service(service: object) -> "TypeGuard[CoarseProjectionService]":
    """Check that the service is the bounded coarse adapter."""
    return type(service) is CoarseProjectionService


@dataclass(frozen=True, slots=True)
class CompletionLendingWindow:
    """One bound native completion window and its MPI call count."""

    operation: Callable[..., Any]
    communicator: int

    @classmethod
    def bind(cls, operation: Callable[..., Any], comm: "Intracomm") -> "CompletionLendingWindow":
        return cls(operation, comm.py2f())

    def __call__(self) -> None:
        self.operation(self.communicator)
        from .distributed import COMMUNICATION

        COMMUNICATION.mpi["Ibarrier"] += 1


def _reset_allocation_authority() -> None:
    global NODE_LOCAL_RANKS, NODE_LOCAL_RANKS_VERIFIED, NODE_MEMORY_ALLOCATION_BYTES
    NODE_LOCAL_RANKS = 1
    NODE_LOCAL_RANKS_VERIFIED = False
    NODE_MEMORY_ALLOCATION_BYTES = None


def _admit_serial_allocation() -> None:
    """Admit serial R=1 only for a one-node/one-task Slurm launch."""
    global NODE_LOCAL_RANKS_VERIFIED, NODE_MEMORY_ALLOCATION_BYTES
    _reset_allocation_authority()
    if (
        os.environ.get("SLURM_JOB_NUM_NODES") != "1"
        or os.environ.get("SLURM_NTASKS") != "1"
        or any(key in os.environ for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK"))
    ):
        return
    from imppy.regncontrol.allocation import allocation_bytes

    allocation = allocation_bytes()
    if allocation is not None:
        NODE_MEMORY_ALLOCATION_BYTES = allocation
        NODE_LOCAL_RANKS_VERIFIED = True


def prepare_native_runtime(parallel: "ParallelConfig") -> None:
    """Apply the typed wait policy before importing numerical libraries.

    Auto leaves serial launches alone and uses passive waiting under MPI.
    ConfigInput has already applied an explicit OMP_WAIT_POLICY override.
    An explicit vendor spin count is retained, not silently rewritten.
    """
    policy = parallel.omp_wait_policy
    if policy == "auto":
        policy = "passive" if parallel.use_mpi else "inherit"
    if policy == "inherit":
        return
    if policy not in ("active", "passive"):
        raise ValueError("invalid parallel.omp_wait_policy")
    desired = policy.upper()
    if os.environ.get("OMP_WAIT_POLICY", "").strip().upper() == desired:
        return
    if any(name in sys.modules for name in ("numpy", "dolfinx", "mpi4py.MPI")):
        raise RuntimeError(
            "OpenMP wait policy must be configured before importing NumPy/DOLFINx/MPI; "
            "set OMP_WAIT_POLICY in the launch environment or use parallel.omp_wait_policy=inherit"
        )
    os.environ["OMP_WAIT_POLICY"] = desired


def process_cpu_slots() -> tuple[int, ...]:
    """Return affinity IDs, or capacity-only slots without affinity.

    The fallback checks a thread/rank budget; it makes no CPU-binding
    claim.
    """
    return process_affinity()


def cpu_allocation_error(affinities: list[tuple[int, ...]], threads: float) -> str:
    """Check that every rank can place its threads without overlap.

    CPU identifiers are node-local. A union-size check alone misses
    conflicting pinned subsets, while checking one rank's mask against all
    ranks rejects correct pinning. Bipartite matching checks the actual
    per-rank masks. This startup-only test does not change affinity or
    promise optimal placement.
    """
    if type(threads) is not int or threads < 1:
        return "thread count must be a positive integer"
    masks = [tuple(sorted(set(mask))) for mask in affinities]
    if any(not mask or any(type(cpu) is not int or cpu < 0 for cpu in mask) for mask in masks):
        return "missing or invalid CPU affinity"
    slots = [mask for mask in masks for _ in range(threads)]
    owners: dict[int, int] = {}

    def place(slot: int, visited: set[int]) -> bool:
        for cpu in slots[slot]:
            if cpu in visited:
                continue
            visited.add(cpu)
            if cpu not in owners or place(owners[cpu], visited):
                owners[cpu] = slot
                return True
        return False

    for slot in range(len(slots)):
        if not place(slot, set()):
            count = len(set().union(*map(set, masks)))
            return (
                f"{len(masks)} node-local ranks x {threads} threads cannot be placed "
                f"without oversubscription in their {count}-CPU affinity union"
            )
    return ""


def reply_pool(text: str | None) -> tuple[int, ...]:
    """Return the IMPY_CONTACT_REPLY_POOL cores for reply threads."""
    return tuple(sorted({int(part) for part in (text or "").split(",") if part.strip()}))


def reply_pool_error(
    records: "Sequence[_RankResources]",
    reply_threads: float,
) -> str:
    """Node-local admission of contact reply threads > 1.

    Without an explicit pool, each rank's complete reply team must fit its
    allowed CPUs concurrently with every other rank's team. This also
    applies to capacity-only slots on platforms without hard CPU affinity.
    An explicit idle-core pool is contained in every rank's affinity mask;
    each rank's own cores are its mask minus the pool, so the pool is
    disjoint from every rank's own cores (the empty master's included), and
    those own cores must place one thread per rank exactly as the
    one-thread admission does. Independent rank teams can answer
    concurrently, so the pool must hold reply_threads - 1 worker threads
    per node-local rank. This checks capacity; it neither pins workers nor
    guarantees disjoint placement by the OpenMP runtime.
    """
    pools = {tuple(row[4]) for row in records}
    if len(pools) != 1:
        return "node-local ranks declare different contact reply pools"
    pool = set(pools.pop())
    if not pool:
        return cpu_allocation_error([row[0] for row in records], reply_threads)
    needed = len(records) * (reply_threads - 1)
    if len(pool) < needed:
        return (
            f"the contact reply pool has {len(pool)} CPUs for {len(records)} concurrent rank teams "
            f"of {reply_threads} reply threads (needs {needed})"
        )
    own = []
    for row in records:
        mask = set(row[0])
        if not pool <= mask:
            return "a rank affinity mask does not contain the contact reply pool"
        if not mask - pool:
            return "a rank has no own CPU outside the contact reply pool"
        own.append(tuple(sorted(mask - pool)))
    return cpu_allocation_error(own, 1)


def lend_admission_error(records: "Sequence[_RankResources]", reply_threads: int) -> str:
    """Node-local admission of lend-only core lending.

    Every rank's mask must be exactly one logical CPU (hardware thread),
    distinct on the node, and no idle-core pool may be declared: the reply
    team's workers run only on the cores of waiting ranks, pinned there per
    region by the borrowing rank. A team needs reply_threads >= 2; the node
    holds at most 256 ranks (the width of a lending line's holder field).
    """
    if not sys.platform.startswith("linux"):
        return "core lending requires Linux CPU affinity; set parallel.lending.contact=off"
    if reply_threads < 2:
        return "core lending needs parallel.contact_reply_threads >= 2"
    if len(records) > 256:
        return f"core lending: {len(records)} node-local ranks exceed 256"
    if any(row[4] for row in records):
        return "core lending uses no idle-core pool: unset IMPY_CONTACT_REPLY_POOL"
    masks = [tuple(row[0]) for row in records]
    if any(len(mask) != 1 for mask in masks):
        return (
            "core lending needs every rank bound to exactly one logical CPU (hardware thread); "
            "use mpirun --map-by core:HWTCPUS --bind-to hwthread"
        )
    return cpu_allocation_error(masks, 1)


def lend_wait_policy_error(policy: str | None, spincount: str | None = None) -> str:
    """Check that lending runs with OMP_WAIT_POLICY=PASSIVE.

    A set GOMP_SPINCOUNT overrides PASSIVE's zero spin in libgomp, so it
    must be unset, blank or 0. policy / spincount: the variables' values,
    None when unset (libgomp reads the policy case-insensitively). '' when
    admitted; the same text as imppy/contact/cpp/core_lending.hpp
    lend_wait_policy_error, which the native setup also applies.
    """
    if policy is None or policy.strip(" \t").upper() != "PASSIVE":
        found = "it unset" if policy is None else f"'{policy}'"
        return (
            "core lending needs OMP_WAIT_POLICY=PASSIVE (an idle reply-team thread must "
            "sleep at once, never spin "
            f"on a lent or parked core); found {found}"
        )
    if spincount is not None and spincount.strip(" \t") not in ("", "0"):
        return (
            "core lending needs GOMP_SPINCOUNT unset or 0 (a set spin count overrides "
            "OMP_WAIT_POLICY=PASSIVE in "
            f"libgomp); found '{spincount}'"
        )
    return ""


def validate_mpi_resources(
    comm: "Intracomm", threads: int, reply_threads: int = 1, lending: str = "off"
) -> None:
    """Take the node census and agree on failure across the job."""
    global NODE_LOCAL_RANKS, NODE_LOCAL_RANKS_VERIFIED, NODE_MEMORY_ALLOCATION_BYTES
    _reset_allocation_authority()
    from mpi4py import MPI

    from imppy.mpi import distributed as ds
    from imppy.regncontrol.allocation import allocation_bytes

    # Split_type and the native nonblocking collectives need MPI 3. Refuse
    # an incompatible runtime before entering the first unsupported
    # collective.
    versions = comm.allgather(MPI.Get_version())
    ds.COMMUNICATION.mpi["allgather"] += 1
    if any(tuple(version) < (3, 0) for version in versions):
        raise RuntimeError(
            "parallel.use_mpi requires MPI 3 or newer on every rank. "
            "Reported MPI versions: " + str(versions)
        )
    node = comm.Split_type(MPI.COMM_TYPE_SHARED, key=comm.rank)
    ds.COMMUNICATION.mpi["Split_type"] += 1
    try:
        error = ""
        affinity: tuple[int, ...] = ()
        pool: tuple[int, ...] = ()
        allocation = None
        try:
            if MPI.Query_thread() < MPI.THREAD_FUNNELED:
                raise RuntimeError("MPI thread support requires THREAD_FUNNELED or higher")
            # Agree malformed rank-local environment values through the
            # same node census as affinity failures, before any rank can
            # escape.
            pool = (
                reply_pool(os.environ.get("IMPY_CONTACT_REPLY_POOL"))
                if reply_threads > 1 or lending == "lend"
                else ()
            )
            affinity = process_cpu_slots()
            allocation = allocation_bytes()
        except Exception as exc:
            error = f"rank {comm.rank}: CPU resource lookup failed: {exc}"
        if (
            lending == "lend" and not error
        ):  # a local refusal, agreed through the census record below
            wait_policy = lend_wait_policy_error(
                os.environ.get("OMP_WAIT_POLICY"), os.environ.get("GOMP_SPINCOUNT")
            )
            error = f"rank {comm.rank}: {wait_policy}" if wait_policy else ""
        records: list[_RankResources] = node.allgather(
            (affinity, error, threads, reply_threads, pool, allocation)
        )
        ds.COMMUNICATION.mpi["allgather"] += 1
        NODE_LOCAL_RANKS = len(records)  # (memory self-report) R_node, from the census itself
        error = "; ".join(row[1] for row in records if row[1])
        if not error:
            try:
                if any(row[2] != threads for row in records):
                    error = "node-local thread budgets disagree"
                elif any(row[3] != reply_threads for row in records):
                    error = "node-local contact reply threads disagree"
                elif lending == "lend":
                    error = lend_admission_error(records, reply_threads)
                elif reply_threads > 1:
                    error = reply_pool_error(records, reply_threads)
                else:
                    error = cpu_allocation_error([row[0] for row in records], threads)
            except Exception as exc:
                error = f"CPU allocation validation failed: {exc}"
        try:
            if lending == "lend" and comm.rank == 0 and not error:
                print(
                    "[contact-lend] lend-only core lending: a fixed reply team of "
                    f"{reply_threads}; the {len(records)} "
                    "node-local ranks are each bound to one distinct logical CPU "
                    "(hardware thread); no idle-core pool; OMP_WAIT_POLICY=PASSIVE",
                    flush=True,
                )
            elif reply_threads > 1 and comm.rank == 0 and not error:
                if pool:
                    print(
                        f"[contact-reply] owner-reply threads {reply_threads} per rank; "
                        f"node-local pool {list(pool)} "
                        f"({len(pool)} CPUs) disjoint from the {len(records)} node-local "
                        "ranks' own CPUs",
                        flush=True,
                    )
                else:
                    print(
                        f"[contact-reply] {len(records)} node-local rank teams of "
                        f"{reply_threads} threads; "
                        "CPU capacity checked; thread placement managed by the runtime",
                        flush=True,
                    )
        except Exception as exc:
            error = f"CPU resource summary failed: {exc}"
        # Do not throw on one host before the other hosts reach startup's
        # next collective. One leader per shared-memory node carries its
        # evidence.
        errors = comm.allgather(f"rank {comm.rank}: {error}" if node.rank == 0 and error else "")
        ds.COMMUNICATION.mpi["allgather"] += 1
    finally:
        node.Free()
        ds.COMMUNICATION.mpi["Free"] += 1
    if any(errors):
        raise RuntimeError(
            "parallel.use_mpi resource admission: " + "; ".join(e for e in errors if e)
        )
    NODE_LOCAL_RANKS_VERIFIED = True
    if allocation is not None and all(row[5] == allocation for row in records):
        NODE_MEMORY_ALLOCATION_BYTES = allocation
