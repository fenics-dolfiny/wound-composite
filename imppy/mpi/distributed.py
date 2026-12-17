"""MPI phase agreement, reductions and physical-vector publication.

Without a distributed communicator, reductions return local values. Nodal
owner/ghost traffic is supplied by the physical vector's exchange protocol.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache
from time import perf_counter_ns
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.reporting import event_timers as _event_timers

if TYPE_CHECKING:
    from typing import Literal, Protocol, TypeGuard, TypeVar, overload

    from mpi4py.MPI import Intracomm, Op

    from imppy.config import Config
    from imppy.constitutive.kernels import ConstitutiveKernels
    from imppy.contact.kernels import ContactKernels
    from imppy.fem.fields import ArrayVector
    from imppy.mpi.parallel import OwnerPublication, PhysicalVector
    from imppy.regncontrol.kernels import RegnControlKernels

    _T = TypeVar("_T")
    _Vector = TypeVar("_Vector", bound=ArrayVector)
    _Kernels = TypeVar("_Kernels", bound=ContactKernels | ConstitutiveKernels | RegnControlKernels)

    class _NativeMixedReduction(Protocol):
        @property
        def input(self) -> npt.NDArray[np.float64]: ...

        @property
        def output(self) -> npt.NDArray[np.float64]: ...

        def reduce(self) -> None: ...

    _MixedFactory = Callable[[Intracomm, int], _NativeMixedReduction]

    # A reduction returns its input unchanged in serial runs; under MPI a
    # scalar comes back as a float and an array as a float64 array of the
    # same shape.
    # A list stays a list for a local reduction. MPI returns a dense array.
    _Reduced = TypeVar(
        "_Reduced", float, npt.NDArray[Any], list[int] | list[float] | npt.NDArray[np.float64]
    )


@cache
def _mpi_api() -> ModuleType:
    from mpi4py import MPI

    return MPI


@dataclass(slots=True)
class CommunicationStats:
    """Per-process counters accumulate until reset() is called.

    Services count selected wrapper entries, including no-ops and nested
    calls. MPI counts completed explicit calls. Service and MPI counts may
    overlap.
    """

    services: Counter = field(default_factory=Counter)
    mpi: Counter = field(default_factory=Counter)

    def reset(self) -> None:
        self.services.clear()
        self.mpi.clear()

    def snapshot(self) -> dict:
        """Return a detached copy of the counters for a report."""
        return {name: dict(getattr(self, name)) for name in ("services", "mpi")}


COMMUNICATION = CommunicationStats()


if TYPE_CHECKING:
    # These overloads describe known buffer lengths at the call sites.
    # A caller choosing the length dynamically can still pass any int.
    @overload
    @contextmanager
    def collective_phase(
        comm: Intracomm | None, label: str, *, max_count: Literal[1, 2, 3, 4, 5]
    ) -> Iterator[npt.NDArray[np.float64]]: ...

    @overload
    @contextmanager
    def collective_phase(
        comm: Intracomm | None, label: str, *, max_count: int = 0
    ) -> Iterator[npt.NDArray[np.float64] | None]: ...


@contextmanager
def collective_phase(
    comm: Intracomm | None, label: str, *, max_count: int = 0
) -> Iterator[npt.NDArray[np.float64] | None]:
    """Agree after LOCAL work before any peer enters the next collective.

    Do not enclose unmatched MPI/FEM collectives. Error strings are
    exchanged only on failure. Optional fixed-width MAX evidence shares the
    failure packet: fill the yielded array during local work, read its
    agreed values after leaving the context. max_count is a rank-uniform
    protocol schema, not a local work count. Evidence must be finite;
    failed work supplies zero placeholders and no caller may consume the
    result before agreement. With no communicator preserve the serial
    exception and traceback.
    """
    if type(max_count) is not int or max_count < 0:
        raise ValueError("phase MAX width must be a non-negative protocol constant")
    # (imppy/reporting/event_timers.py) output-only per-event timers: the
    # body is the work, the trailing agreement the wait. None when
    # output.event_timers is 0, or while no transaction scope records: no
    # clock is read. No scope opens or closes inside a phase body, so the
    # choice made here holds for the whole phase.
    timers = _event_timers.ACTIVE
    if timers is not None and not timers.recording:
        timers = None
    t0 = perf_counter_ns() if timers is not None else 0
    packet = np.zeros(1 + max_count)
    evidence = packet[1:] if max_count else None
    if comm is None or comm.size == 1:
        try:
            yield evidence
            if max_count and not np.all(np.isfinite(packet)):
                raise ValueError("phase MAX evidence must be finite")
        # a failing body is recorded as in the agreed path below; its
        # exception propagates as before
        finally:
            if timers is not None:
                t1 = perf_counter_ns()
                timers.phase(label, t0, t1, t1)
        return
    error = ""
    try:
        yield evidence
        if max_count and not np.all(np.isfinite(packet)):
            raise ValueError("phase MAX evidence must be finite")
    except Exception as exc:
        error = f"rank {comm.rank}: {type(exc).__name__}: {exc}"
        packet.fill(0.0)
        packet[0] = 1.0
    t1 = perf_counter_ns() if timers is not None else 0
    packet[:] = reduce_max(comm, packet)
    if timers is not None:
        timers.phase(label, t0, t1, perf_counter_ns())
    if packet[0]:
        errors = comm.allgather(error)
        COMMUNICATION.mpi["allgather"] += 1
        raise RuntimeError(f"{label}: " + "; ".join(e for e in errors if e))


class SerialComm:
    """Size-one communicator stand-in for standalone witnesses.

    Production execution uses None in serial and an mpi4py communicator in
    MPI.
    """

    rank = 0
    size = 1

    def allreduce(self, value: _T, op: object = None) -> _T:
        return value

    def bcast(self, value: _T, root: int = 0) -> _T:
        return value

    def gather(self, value: _T, root: int = 0) -> list[_T]:
        return [value]

    def Barrier(self) -> None:
        return None


@contextmanager
def opaque_collective(comm: Intracomm | None, label: str) -> Iterator[None]:
    """Fail fast on an exception inside a native MPI call.

    Unlike collective_phase, no trailing agreement is safe here: peers can
    already be blocked inside the native call. This is a fatal MPI failure,
    not a recoverable transaction error. Serial exceptions retain their
    cause. All ranks must enter the call in the same order after local
    preflight.
    """
    try:
        yield
    except Exception as exc:
        if comm is not None and comm.size > 1:
            import sys

            try:
                print(
                    f"{label}: rank {comm.rank}: {type(exc).__name__}: {exc}; "
                    "aborting MPI after native collective failure",
                    file=sys.stderr,
                    flush=True,
                )
            finally:
                comm.Abort(2)
        raise


def is_distributed(comm: Intracomm | None) -> TypeGuard[Intracomm]:
    return comm is not None and int(getattr(comm, "size", 1)) > 1


def status_of(vec: PhysicalVector) -> str:
    return str(vec.GetParallelStatus()).rsplit(".", 1)[-1]


def cumulate(vec: _Vector) -> _Vector:
    """Make assembled partials complete through their physical exchange."""
    COMMUNICATION.services["cumulate"] += 1
    hook = getattr(vec, "_imppy_cumulate", None)
    return vec if hook is None else hook()


def cumulate_partials(vec: PhysicalVector) -> PhysicalVector:
    """Publish the sum of local contributions to shared nodes."""
    COMMUNICATION.services["cumulate_partials"] += 1
    hook = getattr(vec, "_imppy_sum_partials", None)
    return vec if hook is None else hook()


def mark_cumulated(vec: _Vector) -> _Vector:
    """Record that a physical field already holds complete node values."""
    hook = getattr(vec, "_imppy_mark_cumulated", None)
    return vec if hook is None else hook()


def publish_owned(vec: _Vector) -> _Vector:
    """Insert authoritative owner values into physical ghost copies."""
    COMMUNICATION.services["publish_owned"] += 1
    hook = getattr(vec, "_imppy_publish_owned", None)
    return vec if hook is None else hook()


def prepare_owner_publication(
    force: PhysicalVector, history: PhysicalVector, stiffness: PhysicalVector
) -> OwnerPublication:
    """Prepare a joint owner publication, with no communication."""
    return force._imppy_owner_publication(history, stiffness)


def publish_owned_batch(plan: OwnerPublication) -> None:
    """Exchange all fields in the prepared owner-to-ghost plan."""
    COMMUNICATION.services["publish_owned_batch"] += 1
    plan.publish()


def _allreduce(comm: Intracomm, value: _Reduced, op: Op) -> _Reduced:
    COMMUNICATION.services["allreduce"] += 1
    scalar = np.ndim(value) == 0  # ascontiguousarray returns ndim >= 1: remember the shape
    a = np.ascontiguousarray(np.asarray(value, dtype=np.float64)).reshape(-1)
    out = np.empty_like(a)
    comm.Allreduce(a, out, op=op)
    COMMUNICATION.mpi["Allreduce"] += 1
    return float(out[0]) if scalar else out.reshape(np.shape(value))  # type: ignore[return-value]


def reduce_sum(comm: Intracomm | None, value: _Reduced) -> _Reduced:
    if not is_distributed(comm):
        return value
    return _allreduce(comm, value, _mpi_api().SUM)


def reduce_min(comm: Intracomm | None, value: _Reduced) -> _Reduced:
    if not is_distributed(comm):
        return value
    return _allreduce(comm, value, _mpi_api().MIN)


def reduce_max(comm: Intracomm | None, value: _Reduced) -> _Reduced:
    if not is_distributed(comm):
        return value
    return _allreduce(comm, value, _mpi_api().MAX)


@cache
def _mixed_reduction_type() -> _MixedFactory:
    """Admit the source-bound native mixed-reduction callback."""
    from importlib import import_module

    from imppy.contact.kernels import _CPP_MODULE, cpp_source_sha256
    from imppy.cpp._native_layout import verify_native_bundle

    verify_native_bundle(_CPP_MODULE, cpp_source_sha256())
    factory: _MixedFactory = import_module(_CPP_MODULE).NativeMixedReduction
    return factory


class MixedReduction:
    """Reusable SUM/MAX lanes at one dependency boundary.

    Widths/order must be rank-uniform. Construct locally inside a failure
    agreement, fill every active input lane, then call reduce on every
    rank. Results are borrowed until the next call. Distributed paired
    lanes use a source-bound native callback in one Allreduce; serial and
    single-operation plans do not construct an MPI datatype or operation.
    The communicator must outlive the plan, and MPI plans are
    created/used/destroyed on its main thread.
    """

    _native: tuple[Intracomm, _NativeMixedReduction, npt.NDArray[np.float64]] | None

    def __init__(
        self, comm: Intracomm | None, sums: int, maxima: int, *, backend: str = "mpi4py"
    ) -> None:
        if backend != "mpi4py":
            raise ValueError("mixed reduction backend must be mpi4py")
        if type(sums) is not int or type(maxima) is not int or min(sums, maxima) < 0:
            raise ValueError("mixed reduction widths must be non-negative integers")
        self.comm = comm
        self.backend = backend
        if sums and maxima and is_distributed(comm):
            native = _mixed_reduction_type()(comm, max(sums, maxima))
            lanes = native.input
            # Keep both views with their native owner and communicator.
            self._native = comm, native, native.output
        else:
            lanes = np.empty((max(1, sums, maxima), 2))
            self._native = None
        self.sums, self.maxima = lanes[:sums, 0], lanes[:maxima, 1]
        self.sum_result, self.max_result = np.empty(sums), np.empty(maxima)


def reduce_mixed(plan: MixedReduction) -> tuple[npt.NDArray[np.float64], ...]:
    """Reduce the active SUM and MAX lanes into result arrays."""
    COMMUNICATION.services["reduce_mixed"] += 1
    if plan._native is not None:
        comm, native, output = plan._native
        with opaque_collective(comm, "mixed SUM/MAX reduction"):
            native.reduce()
        COMMUNICATION.services["allreduce"] += 1
        COMMUNICATION.mpi["Allreduce"] += 1
        np.copyto(plan.sum_result, output[: plan.sums.size, 0])
        np.copyto(plan.max_result, output[: plan.maxima.size, 1])
    else:
        if plan.sums.size:
            np.copyto(plan.sum_result, reduce_sum(plan.comm, plan.sums))
        if plan.maxima.size:
            np.copyto(plan.max_result, reduce_max(plan.comm, plan.maxima))
    return plan.sum_result, plan.max_result


def reduce_vec(
    comm: Intracomm | None, values: npt.ArrayLike, op_name: str
) -> npt.NDArray[np.float64]:
    """Reduce many scalars in one MPI call ('sum', 'min' or 'max').

    Serial calls return a flat copy without loading MPI; operation names
    are checked in every mode.
    """
    operation = {"sum": "SUM", "min": "MIN", "max": "MAX"}[op_name]
    a = np.ascontiguousarray(np.asarray(values, dtype=np.float64)).reshape(-1)
    if not is_distributed(comm):
        return a.copy()
    return np.asarray(_allreduce(comm, a, getattr(_mpi_api(), operation))).reshape(-1)


def barrier_timed(comm: Intracomm | None) -> float:
    """Wait at a barrier and return this rank's wait in seconds."""
    if not is_distributed(comm):
        return 0.0
    import time as _time

    COMMUNICATION.services["barrier_timed"] += 1
    t = _time.perf_counter()
    comm.Barrier()
    COMMUNICATION.mpi["Barrier"] += 1
    return _time.perf_counter() - t


def owned_sum(
    comm: Intracomm | None, values: npt.NDArray[np.float64], mask: npt.NDArray[np.bool_] | None
) -> float:
    """Sum a complete nodal quantity over its unique physical owners."""
    COMMUNICATION.services["owned_sum"] += 1
    return float(reduce_sum(comm, float(np.sum(np.asarray(values)[mask]))))


def _owned_products(
    pairs: Sequence[tuple[ArrayVector | None, PhysicalVector]],
) -> TypeGuard[Sequence[tuple[PhysicalVector, PhysicalVector]]]:
    """Only complete owner pairs can use the physical vector backend."""
    return all(getattr(a, "_imppy_inner_product", None) is not None for a, _ in pairs)


def inner_products(
    comm: Intracomm,
    pairs: Sequence[tuple[ArrayVector | None, PhysicalVector]],
    *,
    sums: tuple[float, ...] = (),
    prepare_sums: Callable[..., Any] | None = None,
) -> tuple[float, ...]:
    """Reduce physical-vector products and local terms together.

    Every rank supplies the same lane counts. Each vector's owner mask
    selects the disjoint contribution to the global product.
    """

    def local_sums() -> npt.NDArray[np.float64]:
        result = np.asarray(sums if prepare_sums is None else prepare_sums(), dtype=float)
        if result.shape != (len(sums),):
            raise ValueError("local SUM producer returned the wrong shape")
        return result

    if not is_distributed(comm):
        extra = local_sums()
        if not pairs:
            return tuple(map(float, extra))
        if any(getattr(a, "_imppy_inner_product", None) is not None for a, _ in pairs):
            if not _owned_products(pairs):
                raise ValueError("inner-product batch mixes physical vector backends")
            return tuple(float(a._imppy_inner_product(b)) for a, b in pairs) + tuple(
                map(float, extra)
            )
        from imppy.fem.fields import as_array

        products = []
        for a, b in pairs:
            if a is None:
                raise ValueError("missing force for an active work channel")
            products.append(float(np.dot(as_array(a), as_array(b))))
        return tuple(products) + tuple(map(float, extra))
    values = np.zeros(len(pairs) + len(sums) + 1)
    error = ""
    try:
        if any(getattr(a, "_imppy_inner_product", None) is not None for a, _ in pairs):
            if not _owned_products(pairs):
                raise ValueError("inner-product batch mixes physical vector backends")
            values[1 : 1 + len(pairs)] = [a._imppy_inner_product(b) for a, b in pairs]
        elif pairs:
            raise ValueError("distributed inner products require physical vector owners")
        values[1 + len(pairs) :] = local_sums()
    except Exception as exc:
        values[0] = 1.0
        error = f"rank {comm.rank}: {type(exc).__name__}: {exc}"
    totals = reduce_sum(comm, values)
    if totals[0]:
        errors = comm.allgather(error)
        COMMUNICATION.mpi["allgather"] += 1
        raise RuntimeError("complete-vector inner products: " + "; ".join(e for e in errors if e))
    return tuple(float(value) for value in totals[1:])


def vector_norm(
    comm: Intracomm | None, vec: ArrayVector, owned: npt.NDArray[np.bool_] | None
) -> float:
    """Return the global Euclidean norm, counting shared DOFs once.

    Cumulate a scratch copy if the input contains partial element sums.
    Never change the force/vector status merely because debug output is
    enabled.
    """
    from imppy.fem.fields import as_array

    if not is_distributed(comm):
        return float(np.linalg.norm(as_array(vec)))
    from imppy.mpi.parallel import PhysicalVector

    # A partial vector needs an exchange. Agree on that choice before
    # any rank enters the exchange or skips straight to the global sum.
    with collective_phase(comm, "distributed vector norm", max_count=2) as states:
        if not isinstance(vec, PhysicalVector):
            raise TypeError("distributed norms require a physical vector")
        if owned is None:
            owned = np.tile(vec.mesh.owned_mask, vec.components)
        if owned.dtype != np.bool_ or owned.shape != (vec.size,):
            raise ValueError("the norm needs one ownership flag per vector entry")
        partial = vec.GetParallelStatus() == "DISTRIBUTED"
        states[int(partial)] = 1.0
        full = vec
        if partial:
            full = vec.CreateVector()
            full.data = vec
            full.SetParallelStatus("DISTRIBUTED")
    if states[0] and states[1]:
        raise ValueError("distributed norm ranks disagree on vector assembly status")
    if partial:
        cumulate(full)
    values = as_array(full)
    return float(np.sqrt(owned_sum(comm, values * values, owned)))


def first_found(
    comm: Intracomm | None, found: bool, value: float, what: str, *, error: str = ""
) -> float:
    """Publish the lowest-rank finite observation in one allgather.

    Several ranks may supply the same observation; their agreement is the
    caller's contract. A rank that could not evaluate locally passes
    ``error`` instead of raising before its peers gather. Invalid local
    scalars and any supplied error are refused on every rank before a value
    is consumed. When ``found`` is false the placeholder value is ignored.
    Serial calls preserve scalar-conversion errors and refuse an
    unavailable observation.
    """
    group = comm if is_distributed(comm) else None
    local_error = str(error) if error else ""
    local_value = 0.0
    try:
        found = bool(found)
        if not local_error and found:
            local_value = float(value)
            if not np.isfinite(local_value):
                raise ValueError("observation must be finite")
    except Exception as exc:
        if group is None:
            raise
        local_error = f"{type(exc).__name__}: {exc}"
        found = False
    if group is None:
        if local_error:
            raise RuntimeError(f"{what}: {local_error}")
        if not found:
            raise RuntimeError(f"{what}: not evaluable")
        return local_value
    COMMUNICATION.services["first_found"] += 1
    pairs: list[tuple[bool, float, str]] = group.allgather((found, local_value, local_error))
    COMMUNICATION.mpi["allgather"] += 1
    errors = [f"rank {rank}: {message}" for rank, (_, _, message) in enumerate(pairs) if message]
    if errors:
        raise RuntimeError(f"{what}: " + "; ".join(errors))
    for f, v, _ in pairs:
        if f:
            return v
    raise RuntimeError(f"{what}: no rank of {int(group.size)} can evaluate it")


def vertex_matcher(
    keys_b: npt.NDArray[np.int64],
) -> Callable[[npt.NDArray[np.int64]], npt.NDArray[np.int64]]:
    """Prepare one reference-key snapshot for local vertex maps."""
    order = np.argsort(keys_b)
    sorted_keys = keys_b[order]

    def match(keys_a: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
        out = np.full(len(keys_a), -1, dtype=np.int64)
        if not len(sorted_keys) or not len(keys_a):
            return out
        pos = np.minimum(np.searchsorted(sorted_keys, keys_a), len(sorted_keys) - 1)
        hit = sorted_keys[pos] == keys_a
        out[hit] = order[pos[hit]]
        return out

    return match


def match_vertices(
    keys_a: npt.NDArray[np.int64], keys_b: npt.NDArray[np.int64]
) -> npt.NDArray[np.int64]:
    """Map the vertices of `keys_a` to those of `keys_b` (-1: absent)."""
    if not len(keys_a):
        return np.empty(0, dtype=np.int64)
    return vertex_matcher(keys_b)(keys_a)


def local_vertex_values(
    serial_values: Mapping[int, _T], serial_to_local: Mapping[int, int]
) -> dict[int, _T]:
    """Restrict a sparse serial-node field to local vertex numbering.

    serial_to_local maps serial node identifiers to local indices and is
    cached by the caller. Shared vertices must be included on EVERY local
    copy, not just their owner: nodal accelerations consume cumulated
    values. An empty master partition returns an empty dict.
    """
    return {
        serial_to_local[node]: value
        for node, value in serial_values.items()
        if node in serial_to_local
    }


def select_rank_local_kernels(
    cfg: Config, factory: Callable[..., _Kernels], family: str, *, comm: Intracomm | None = None
) -> _Kernels:
    """Agree on a kernel bundle within ``comm``.

    Local construction must finish (or refuse) everywhere before any rank
    enters the driver. Empty and unequal batches are normal on a mesh
    partition. Without a communicator construction is local. Never infer
    COMM_WORLD: independent solver groups and serial owners may share an
    MPI process.
    """
    if comm is None or comm.size == 1:
        return factory()
    error = ""
    try:
        bundle = factory()
        # Finish local metadata access before agreeing that every rank
        # can enter the fingerprint exchange.
        fingerprint = (bundle.name, bundle.source_sha256, int(cfg.output.threads), np.__version__)
    except Exception as exc:
        bundle = None
        error = f"{type(exc).__name__}: {exc}"
    errors = comm.allgather(error)
    COMMUNICATION.mpi["allgather"] += 1
    if bundle is None or any(errors):
        raise RuntimeError(
            f"{family} kernels refused under MPI: "
            + "; ".join(f"rank {r}: {message}" for r, message in enumerate(errors) if message)
        )
    fingerprints = comm.allgather(fingerprint)
    COMMUNICATION.mpi["allgather"] += 1
    if any(value != fingerprints[0] for value in fingerprints):
        raise RuntimeError(f"{family} kernel fingerprints differ across ranks: {fingerprints!r}")
    return bundle


def owned_rows_mean(
    comm: Intracomm, rows: npt.ArrayLike, owned_rows: npt.ArrayLike, n_total: int
) -> np.ndarray:
    """Return the mean over ALL rows of a distributed (n, 3) set.

    An empty part contributes zeros.
    """
    from mpi4py import MPI

    rows = np.asarray(rows, dtype=np.float64).reshape(-1, 3)
    part = rows[np.asarray(owned_rows, dtype=bool)].sum(axis=0) if rows.shape[0] else np.zeros(3)
    tot = np.empty(3)
    comm.Allreduce(np.ascontiguousarray(part, dtype=np.float64), tot, op=MPI.SUM)
    COMMUNICATION.mpi["Allreduce"] += 1
    return tot / float(n_total)
