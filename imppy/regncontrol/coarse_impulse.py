"""Bounded rare-path coarse QP proposals; original owned-row KKT decides.

Supported native distributed QPs can enter after one cold local sweep;
other initial QPs enter after the full local solver refuses. A directly
accepted coarse solve may also schedule recovery first on later expanded
QPs in the SAME projection call. Sparse rows go to one coordinator,
complete free-support components are solved, and only multipliers return.
No private dense/whitened velocity is published. The returned
original-stencil iterate is a private solve proposal; its globally agreed
KKT Boolean decides acceptance. An unqualified pair can seed the original
operator's refinement. Oversized or bounded-refused proposals leave the
caller's arrays untouched.
"""

import mmap
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from imppy.regncontrol.distributed import DistributedRegnControl
    from imppy.regncontrol.kernels import PreparedImpulse

_MAX_BYTES = 64 * 1024**2  # Software workspace admission, not a physics tolerance.
_MPI_COUNT_MAX = np.iinfo(np.int32).max


# An optional-start handoff before ANY optimizer runs. The caller releases
# optional hints before repeating the original cold admission.
class _ColdRequired:
    """No optimizer ran. Release warm-start storage before retrying."""


_COLD_REQUIRED = _ColdRequired()

if TYPE_CHECKING:
    _F64 = npt.NDArray[np.float64]
    _ComponentArgs = tuple[int | npt.NDArray[np.int64] | _F64, ...]
    ProjectionResult = tuple[_F64, _F64, list[bool | float], int] | _ColdRequired | None


def _proposal(result: object, kind: str) -> tuple[object, object] | None:
    """Distinguish a worker's explicit refusal from a malformed reply."""
    if (
        not isinstance(result, (tuple, list))
        or len(result) != 3
        or not isinstance(result[0], (bool, np.bool_))
    ):
        raise ValueError(f"invalid bounded coarse {kind} result")
    return (result[1], result[2]) if result[0] else None


def _coordinator(
    integer: npt.NDArray[np.int64],
    real: npt.NDArray[np.float64],
    counts: npt.NDArray[np.int64],
    retained: int,
    solve: Callable[..., object],
    budget: int,
    *,
    previous: bool = False,
    paired: bool = False,
    solve_dual: Callable[..., Any] | None = None,
    labels_fill: Callable[..., Any] | None = None,
    csr_fill: Callable[..., Any] | None = None,
) -> "tuple[_F64, int] | _ColdRequired | None":
    """Decode complete original rows; propose every component or none."""
    nr, ns, nu = (int(sum(int(v) for v in counts[:, j])) for j in range(3))
    if nr == 0:
        return np.empty(0), 0
    offsets = np.empty(nr + 1, np.int64)
    slot_ids = np.empty(ns, np.int64)
    gradients = np.empty((ns, 3))
    scales, rhs, atol, dual_atol = (np.empty(nr) for _ in range(4))
    point_ids, owners = np.empty(nu, np.int64), np.empty(nu, np.int64)
    inverse, initial = np.empty((nu, 3)), np.empty((nu, 3))
    warm = previous or paired
    prior = np.empty((nu, 3)) if warm else None
    current_lam = np.empty(nr) if paired else None
    ir = fr = row = slot = point = 0
    for local_rows, local_slots, local_points, _ in counts:
        r, s, u = int(local_rows), int(local_slots), int(local_points)
        offsets[row : row + r + 1] = integer[ir : ir + r + 1] + slot
        ir += r + 1
        slot_ids[slot : slot + s] = integer[ir : ir + s]
        ir += s
        point_ids[point : point + u] = integer[ir : ir + u]
        ir += u
        owners[point : point + u] = integer[ir : ir + u]
        ir += u
        gradients[slot : slot + s] = real[fr : fr + 3 * s].reshape(s, 3)
        fr += 3 * s
        scales[row : row + r] = real[fr : fr + r]
        fr += r
        rhs[row : row + r] = real[fr : fr + r]
        fr += r
        atol[row : row + r] = real[fr : fr + r]
        fr += r
        dual_atol[row : row + r] = real[fr : fr + r]
        fr += r
        inverse[point : point + u] = real[fr : fr + 3 * u].reshape(u, 3)
        fr += 3 * u
        initial[point : point + u] = real[fr : fr + 3 * u].reshape(u, 3)
        fr += 3 * u
        if prior is not None:
            prior[point : point + u] = real[fr : fr + 3 * u].reshape(u, 3)
            fr += 3 * u
        if current_lam is not None:
            current_lam[row : row + r] = real[fr : fr + r]
            fr += r
        row += r
        slot += s
        point += u
    if ir != len(integer) or fr != len(real):
        raise ValueError("coarse sparse packet length mismatch")

    # Every observed shared copy must carry exactly the same fixed operator
    # metric, initial velocity and setup ownership. Do not average
    # mismatches.
    order = np.argsort(point_ids, kind="stable")
    sorted_ids = point_ids[order]
    first = np.r_[True, sorted_ids[1:] != sorted_ids[:-1]]
    repeated = np.flatnonzero(~first)
    left, right = order[repeated - 1], order[repeated]
    if (
        np.any(owners[left] != owners[right])
        or np.any(inverse.view(np.uint64)[left] != inverse.view(np.uint64)[right])
        or np.any(initial.view(np.uint64)[left] != initial.view(np.uint64)[right])
        or (
            prior is not None
            and np.any(prior.view(np.uint64)[left] != prior.view(np.uint64)[right])
        )
    ):
        raise ValueError("coarse shared mass, initial/previous velocity or ownership disagrees")
    selected = order[first]
    canonical = point_ids[selected]
    metric = inverse[selected].T.reshape(-1)
    position = np.searchsorted(canonical, slot_ids)
    if np.any(position >= len(canonical)) or np.any(canonical[position] != slot_ids):
        raise ValueError("coarse row support has no metric authority")
    vertex_count = len(canonical)
    slot_rows = np.repeat(np.arange(nr, dtype=np.int64), np.diff(offsets))
    all_rows = np.repeat(slot_rows, 3)
    all_dofs = (position[:, None] + vertex_count * np.arange(3)).reshape(-1)
    all_gradients = gradients.reshape(-1)
    free = (all_gradients != 0.0) & (metric[all_dofs] > 0.0)
    free_rows, free_dofs, free_gradients = all_rows[free], all_dofs[free], all_gradients[free]
    weighted = free_gradients * np.sqrt(metric[free_dofs]) / scales[free_rows]
    if not np.isfinite(weighted).all():
        raise FloatingPointError("nonfinite coarse mass-whitened slot")

    def normalized_start(
        dofs: npt.NDArray[np.int64],
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64]]:
        """Form x = M^(1/2)(v_previous-v*) in caller-released scratch."""
        points, axes = selected[dofs % vertex_count], dofs // vertex_count
        if prior is None:
            raise RuntimeError("coarse start requires a previous velocity")
        seed = prior[points, axes]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            seed -= initial[points, axes]
            seed /= np.sqrt(metric[dofs])
        return points, axes, seed

    if current_lam is not None:
        if not callable(solve_dual):
            raise ValueError("coarse paired proposal requires its native callable")
        # Validate EVERY optional normalization before ANY component
        # optimizer. These temporaries fit the pre-admitted worst-component
        # bound and die here; no per-component seed cache or persistent
        # state is kept.
        hint_dofs = np.unique(free_dofs)
        points, axes, seed = normalized_start(hint_dofs)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            dual_seed = current_lam * scales
        valid = (
            np.isfinite(seed).all() and np.isfinite(dual_seed).all() and not np.any(dual_seed < 0.0)
        )
        del hint_dofs, points, axes, seed, dual_seed
        if not valid:
            return _COLD_REQUIRED

    # Conservative incidence: retain each original nonzero slot, including
    # duplicate signed slots. Cancellation cannot disconnect a real
    # coupling.
    parent = np.arange(nr, dtype=np.int64)

    incidence = np.argsort(free_dofs, kind="stable")
    if labels_fill is None:

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = int(parent[index])
            return index

        for j in range(1, len(incidence)):
            previous_slot, current_slot = int(incidence[j - 1]), int(incidence[j])
            if free_dofs[previous_slot] == free_dofs[current_slot]:
                a, b = find(int(free_rows[previous_slot])), find(int(free_rows[current_slot]))
                parent[max(a, b)] = min(a, b)
        labels = np.array([find(j) for j in range(nr)], dtype=np.int64)
    else:
        labels = np.empty(nr, dtype=np.int64)
        labels_fill(free_rows, free_dofs, incidence, parent, labels)
    multipliers = np.zeros(nr)

    def publish_component(rows: npt.NDArray[np.int64], values: object, work: object) -> int:
        """Validate the bounded proposal, then unscale and publish it."""
        if (
            not isinstance(values, np.ndarray)
            or values.shape != (len(rows),)
            or values.dtype != np.float64
            or not np.isfinite(values).all()
            or np.any(values < 0.0)
            # bool and timedelta64 both inherit from integer types.
            or isinstance(work, (bool, np.timedelta64))
            or not isinstance(work, (int, np.integer))
            or not 0 <= work <= 100
        ):
            raise ValueError("invalid bounded coarse multiplier proposal")
        multipliers[rows] = values / scales[rows]
        return int(work)

    local_row = np.full(nr, -1, np.int64)
    visits = 0
    component_labels = np.unique(labels)
    pending: list[tuple[npt.NDArray[np.int64], tuple[Any, ...]]] | None = None
    batch = None
    batch_retained = 0
    grouped_rows = grouped_slots = None
    if len(component_labels) > 1:
        from imppy.mpi.execution import is_bounded_coarse_service

        bounded = solve if is_bounded_coarse_service(solve) else None
        native_warm = warm and bounded is not None
        if (
            bounded is not None
            and warm
            and (
                not callable(bounded.batch)
                or getattr(solve, "accepts_batched_optimizer_starts", False) is not True
            )
        ):
            # A native warm route may not split one bounded batch into
            # independently budgeted children. No optimizer has run yet.
            return _COLD_REQUIRED
        if (
            bounded is not None
            and callable(bounded.batch)
            and type(retained) is int
            and 0 <= retained < _MAX_BYTES
        ):
            # Sum of the old component bounds: C,M <= nr and sum(n_c) <= K.
            # Retain full CSR base capacities, pending rows and descriptor
            # storage. This overcharges builders even after they are
            # released.
            k_free = len(free_rows)
            batch_retained = retained + 8 * (7 * nr + 7 * k_free) + 4096 * nr
            if warm:
                # sum(n_component)<=K and sum(m_component)<=nr. Keep every
                # pending seed and all normalization temporaries charged.
                batch_retained += 8 * (7 * k_free + (3 * nr if paired else 0))
            try:
                page = mmap.PAGESIZE
            except (OSError, ValueError):
                page = 0
            if page > 0:
                input_upper = 256 * (nr + 1) + 8 * (5 * nr + 2 * k_free)
                if warm:
                    input_upper += 8 * (k_free + (nr if paired else 0))
                output_upper = 256 * (nr + 1) + 8 * nr
                reserved_upper = (
                    batch_retained
                    + ((input_upper + page - 1) // page) * page
                    + ((output_upper + page - 1) // page) * page
                    + 65536
                    + 8 * nr
                )
                if reserved_upper < _MAX_BYTES:
                    batch, pending = bounded.batch, []
        if native_warm and pending is None:
            return _COLD_REQUIRED
        if bounded is not None:
            # Labels are complete: parent and raw free gradients are dead.
            # Their nr/K storage pays for the two grouped permutations;
            # incidence's existing K buffer becomes the component key
            # array. The conservative retained support/sort bound is
            # unchanged.
            del parent, free_gradients
            try:
                np.take(labels, free_rows, out=incidence)
                grouped_rows = np.argsort(labels, kind="stable")
                grouped_slots = np.argsort(incidence, kind="stable")
            except MemoryError:
                # Optional preparation allocation must preserve the
                # original route, including its later all-component
                # admission/refusal.
                grouped_rows = grouped_slots = None
    for label in component_labels:
        if grouped_rows is None or grouped_slots is None:
            rows = np.flatnonzero(labels == label)
            local_row.fill(-1)
            local_row[rows] = np.arange(len(rows))
            indices = np.flatnonzero(local_row[free_rows] >= 0)
        else:
            left = np.searchsorted(labels, label, side="left", sorter=grouped_rows)
            right = np.searchsorted(labels, label, side="right", sorter=grouped_rows)
            rows = grouped_rows[left:right]
            left = np.searchsorted(incidence, label, side="left", sorter=grouped_slots)
            right = np.searchsorted(incidence, label, side="right", sorter=grouped_slots)
            indices = grouped_slots[left:right]
            local_row[rows] = np.arange(len(rows))
        dofs = np.unique(free_dofs[indices])
        m, n = len(rows), len(dofs)
        if not n:
            if np.any(rhs[rows] > 0.0):
                return None
            continue
        # Canonical CSR retains every row and the original duplicate-slot
        # addition order. No host dense matrix, Gram or row-space QR
        # exists. Charge sorting/CSR/tolerance temporaries before
        # allocating them; the native proposer separately charges memfds
        # and its ENTIRE VM.
        k = len(indices)
        # Warm normalization needs canonical point/component index arrays,
        # one seed and its advanced-index/square-root temporaries. Bound
        # their peak before allocating; no seed survives this projection
        # call.
        component_bytes = 8 * (m + 1 + 6 * k + 4 * m + n)
        use_previous = warm and retained + component_bytes + 8 * 7 * n < _MAX_BYTES
        if use_previous:
            component_bytes += 8 * 7 * n
        if paired:
            component_bytes += 8 * 3 * m
            if not use_previous:
                if pending is not None:
                    return _COLD_REQUIRED
                raise RuntimeError("coarse paired start escaped all-component admission")
        if retained + component_bytes >= _MAX_BYTES:
            if warm and pending is not None:
                return _COLD_REQUIRED
            return None
        columns = np.searchsorted(dofs, free_dofs[indices])
        row_ids = local_row[free_rows[indices]]
        order = np.argsort(columns, kind="stable")
        order = order[np.argsort(row_ids[order], kind="stable")]
        ptr = np.zeros(m + 1, dtype=np.int64)
        col = np.empty(k, dtype=np.int64)
        data = np.empty(k)
        if csr_fill is None:
            used = 0
            previous_row = previous_column = -1
            for place in order:
                row, column = int(row_ids[place]), int(columns[place])
                if row != previous_row or column != previous_column:
                    col[used] = column
                    data[used] = 0.0
                    used += 1
                    ptr[row + 1] += 1
                    previous_row, previous_column = row, column
                data[used - 1] += weighted[indices[place]]
            np.cumsum(ptr, out=ptr)
        else:
            used = csr_fill(row_ids, columns, order, indices, weighted, ptr, col, data)
            if type(used) is not int or not 0 <= used <= k:
                raise ValueError("invalid native coarse CSR extent")
        # Fixed sparse proposal policy100outer/1500inner/10refine; this is
        # independent of the original local PGS budget. Original gates
        # decide.
        arguments: _ComponentArgs = (
            ptr,
            col[:used],
            data[:used],
            n,
            rhs[rows],
            atol[rows],
            dual_atol[rows],
            retained + component_bytes,
        )
        if use_previous:
            points, axes, seed = normalized_start(dofs)
            if not np.isfinite(seed).all():
                if paired:
                    raise FloatingPointError("coarse paired normalization changed after admission")
                # The physical input is finite; only its optional
                # mass-scaled hint overflowed. Select the original cold
                # solve ONCE.
                component_bytes -= 8 * 7 * n
                arguments = (*arguments[:-1], retained + component_bytes)
                del points, axes, seed
                use_previous = False
            else:
                arguments += (seed,)
        if current_lam is not None:
            dual_seed = current_lam[rows] * scales[rows]
            if not np.isfinite(dual_seed).all() or np.any(dual_seed < 0.0):
                raise FloatingPointError("coarse paired dual changed after admission")
            arguments += (dual_seed,)
        if pending is not None:
            pending.append((rows, arguments))
            del ptr, col, data, columns, row_ids, order, arguments
            continue
        # The paired service is checked before any component is solved.
        solver = solve_dual if paired else solve
        assert solver is not None
        result = _proposal(solver(*arguments), "component")
        if result is None:
            return None
        visits += publish_component(rows, *result)
        del ptr, col, data, columns, row_ids, order, result, arguments
        if use_previous:
            del points, axes, seed
        if paired:
            del dual_seed
    if pending:
        assert batch is not None  # Pending rows are allocated with the batch service.
        result = _proposal(
            batch(tuple(arguments for _, arguments in pending), batch_retained), "batch"
        )
        if result is None:
            return None
        outputs, works = result
        if (
            not isinstance(outputs, tuple)
            or not isinstance(works, tuple)
            or len(outputs) != len(pending)
            or len(works) != len(pending)
        ):
            raise ValueError("invalid bounded coarse batch result")
        for (rows, _), values, work in zip(pending, outputs, works):
            visits += publish_component(rows, values, work)
    if not np.isfinite(multipliers).all():
        raise FloatingPointError("nonfinite unscaled coarse multipliers")
    return multipliers, visits


def _layout(counts: npt.NDArray[np.int64]) -> tuple[memoryview, memoryview]:
    """Expose counts and shifts to MPI without boxing integers."""
    shifts = np.empty_like(counts)
    shifts[0] = 0
    np.cumsum(counts[:-1], out=shifts[1:])
    return memoryview(counts), memoryview(shifts)


def try_projection(
    packed: tuple[
        npt.NDArray[np.int64],
        npt.NDArray[np.int64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ],
    initial: npt.NDArray[np.float64],
    inverse_mass: npt.NDArray[np.float64],
    *,
    workspace: "PreparedImpulse | None",
    parallel: "DistributedRegnControl | None",
    solve_coarse: Callable[..., object] | None,
    atol_lam: npt.ArrayLike,
    atol_phi: npt.ArrayLike,
    rtol: float,
    budget: int,
    previous_velocity: npt.NDArray[np.float64] | None = None,
    current_iterate: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None = None,
    labels_fill: Callable[..., Any] | None = None,
    csr_fill: Callable[..., Any] | None = None,
) -> "ProjectionResult":
    """Return a private proposal, None, or the pre-solve _COLD_REQUIRED.

    A tuple is not acceptance: its returned checked field must pass before
    publication. Otherwise its matching iterate may seed original-operator
    refinement. The original local stage and its arrays are not mutated.
    The explicit extra-array workspace admission is a software resource
    bound. The worker has fixed 100 outer / 1500 inner / 10 refinement
    bounds per component. The returned work counts actual outer iterations,
    not local PGS sweeps. previous_velocity, when present, is a finite
    private endpoint from this same projection call. It supplies only the
    proposer's starting guess: initial, the objective, all original rows
    and final KKT authority are fixed. _COLD_REQUIRED promises that no
    component optimizer has been called. Its owner must release optional
    starts before retrying cold admission. current_iterate borrows a native
    MPI private start: first-QP cold SOR, or an accepted predecessor
    velocity with mapped unchanged-row multipliers. The latter need not be
    stationary on the expanded operator. Its paired hint is optional; any
    capability/resource/normalization miss precedes every optimizer and
    lets the caller release dual storage before old admission.
    """
    from imppy.mpi import distributed as ds
    from imppy.regncontrol.distributed import impulse_phase

    comm = parallel.comm if parallel is not None else None
    rank, size = (int(comm.rank), int(comm.size)) if comm is not None else (0, 1)
    with impulse_phase(parallel, "DC coarse availability", max_count=5) as available:
        identity = getattr(parallel, "coarse_identity", None)
        available[0] = float(
            solve_coarse is None or workspace is None or (parallel is not None and identity is None)
        )
        available[1] = float(previous_velocity is not None)
        available[2] = float(previous_velocity is None)
        solve_dual = (
            getattr(solve_coarse, "with_dual", None) if current_iterate is not None else None
        )
        available[3] = float(
            current_iterate is None or not callable(solve_dual) or comm is None or size <= 1
        )
        available[4] = float(current_iterate is not None)
    if available[1] and available[2]:
        raise ValueError("coarse previous-iterate availability differs across ranks")
    if available[0]:
        return None
    assert workspace is not None and solve_coarse is not None  # Agreed above.
    if available[4] and available[3]:
        return _COLD_REQUIRED
    paired = not bool(available[3])
    accepted_pair = paired and bool(available[1])
    previous = bool(available[1]) and not paired
    warm = previous or paired
    with impulse_phase(parallel, "DC coarse sparse count admission", max_count=1) as oversized:
        off, vertices, gradients, diagonal, target = packed
        nr, ns, nd = len(diagonal), len(vertices), len(initial)
        if nd % 3 or inverse_mass.shape != initial.shape:
            raise ValueError("coarse physical vector shape mismatch")
        if previous and (
            not isinstance(previous_velocity, np.ndarray)
            or previous_velocity.dtype != np.float64
            or previous_velocity.shape != initial.shape
            or not np.isfinite(previous_velocity).all()
        ):
            raise ValueError(
                "coarse previous physical iterate must be a finite matching float64 vector"
            )
        if paired:
            assert current_iterate is not None  # All ranks have a paired start.
            current_velocity, current_lam = current_iterate
            if (
                not isinstance(current_velocity, np.ndarray)
                or current_velocity.dtype != np.float64
                or current_velocity.shape != initial.shape
                or not isinstance(current_lam, np.ndarray)
                or current_lam.dtype != np.float64
                or current_lam.shape != (nr,)
            ):
                raise ValueError("coarse paired iterate requires matching float64 physical arrays")
        # Refuse huge input lengths BEFORE unique/sort or private vector
        # allocation; a failed resource admission must not build the
        # payload.
        oversized[0] = float(
            8 * ((6 if paired else 5) * nr + 1 + 8 * ns)
            + (32 if warm else 24) * nd
            + 4096 * size
            + (64 * nr if accepted_pair else 0)
            > _MAX_BYTES
        )
        if not oversized[0]:
            if (
                off.shape != (nr + 1,)
                or off[0] != 0
                or off[-1] != ns
                or np.any(off < 0)
                or np.any(off > ns)
                or np.any(np.diff(off) < 0)
            ):
                raise ValueError("invalid coarse sparse row offsets")
            used = np.unique(vertices)
            if np.any(used < 0) or np.any(used >= nd // 3):
                raise ValueError("invalid coarse physical row support")
            nu = len(used)
            ni, nf = (
                nr + 1 + ns + 2 * nu,
                3 * ns + (5 if paired else 4) * nr + (9 if warm else 6) * nu,
            )
            oversized[0] = float(
                8 * (ni + nf) + 8 * size * 4 > _MAX_BYTES or max(ni, nf) > _MPI_COUNT_MAX
            )
    if oversized[0]:
        return _COLD_REQUIRED if warm else None
    with impulse_phase(parallel, "DC coarse count workspace"):
        local_counts = np.array([nr, ns, nu, nd], dtype=np.int64)
        counts = np.empty((size, 4), dtype=np.int64)
        if comm is not None:
            from mpi4py import MPI
    if comm is not None:
        with ds.opaque_collective(comm, "DC coarse fixed counts"):
            comm.Allgather(local_counts, counts)
        ds.COMMUNICATION.mpi["Allgather"] += 1
    else:
        counts[0] = local_counts
    with impulse_phase(parallel, "DC coarse bounded wire admission", max_count=1) as oversized:
        integer_counts = np.array(
            [int(r) + 1 + int(s) + 2 * int(u) for r, s, u, _ in counts], dtype=np.int64
        )
        real_counts = np.array(
            [
                3 * int(s) + (5 if paired else 4) * int(r) + (9 if warm else 6) * int(u)
                for r, s, u, _ in counts
            ],
            dtype=np.int64,
        )
        total_i, total_f = sum(map(int, integer_counts)), sum(map(int, real_counts))
        wire_bytes = 8 * (total_i + total_f)
        # Three wire-sized sets cover retained send/receive/decoded arrays;
        # support/incidence work uses no Python per-coefficient object
        # cloud.
        retained = (
            3 * wire_bytes
            + 8 * 64 * sum(int(v) for v in counts[:, :3].reshape(-1))
            + 4096 * size
            + (32 if warm else 24) * int(max(counts[:, 3], default=0))
        )
        if accepted_pair:
            # old lambda/owned targets, mapped lambda and bounded row
            # scratch; oldR<=newR on the genuine append-only transaction.
            # No old CSR.
            retained += 64 * sum(int(v) for v in counts[:, 0])
        oversized[0] = float(retained > _MAX_BYTES or max(total_i, total_f) > _MPI_COUNT_MAX)
        if warm:
            # Admit every possible component's warm temporaries before the
            # first solve: m<=nr, k<=3ns, n<=3nu. A later component cannot
            # require discarding earlier numerical work to release the
            # hint.
            total_r = sum(int(v) for v in counts[:, 0])
            total_s = sum(int(v) for v in counts[:, 1])
            total_u = sum(int(v) for v in counts[:, 2])
            component_bound = 8 * ((8 if paired else 5) * total_r + 1 + 18 * total_s + 24 * total_u)
            if paired:
                # V3 cold/primal/paired bodies retain the128-byte header.
                # Include worst component memfds, returned multipliers and
                # bootstrap reservation, not just host seed temporaries.
                page = mmap.PAGESIZE
                if page <= 0:
                    raise ValueError("invalid coarse process page size")

                def pages(length: int) -> int:
                    return ((length + page - 1) // page) * page

                component_bound += (
                    pages(128 + 8 * (5 * total_r + 6 * total_s + 1 + 3 * total_u))
                    + pages(128 + 8 * total_r)
                    + 65536
                    + 8 * total_r
                )
            oversized[0] = max(oversized[0], float(retained + component_bound >= _MAX_BYTES))
    if oversized[0]:
        return _COLD_REQUIRED if warm else None
    with impulse_phase(parallel, "DC coarse immutable sparse payload"):
        scales = workspace.global_scales()
        raw = np.empty(nr)
        workspace.row_product(initial, raw)
        rhs = (target - raw) / scales
        normalized_atol = np.asarray(atol_phi) / scales
        normalized_dual = np.asarray(atol_lam) * scales
        if parallel is None:
            ids, node_owners = used, np.zeros(nu, dtype=np.int64)
        else:
            assert identity is not None
            vertex_ids, vertex_owners, global_vertices = identity
            if (
                vertex_ids.shape != (nd // 3,)
                or vertex_owners.shape != vertex_ids.shape
                or vertex_ids.dtype != np.int64
                or vertex_owners.dtype != np.int64
            ):
                raise ValueError("coarse mesh identities require original int64 vertex maps")
            ids, node_owners = vertex_ids[used], vertex_owners[used]
            if (
                np.any(ids < 0)
                or np.any(ids >= int(global_vertices))
                or len(np.unique(ids)) != nu
                or np.any(node_owners < 0)
                or np.any(node_owners >= size)
            ):
                raise ValueError("coarse mesh identity or ownership is invalid")
            if np.any(parallel.owned.reshape(3, -1).T[used] != (node_owners == rank)[:, None]):
                raise ValueError("coarse mesh identity differs from actual DOF ownership")
        slot_ids = ids[np.searchsorted(used, vertices)]
        metric, velocity = inverse_mass.reshape(3, -1).T[used], initial.reshape(3, -1).T[used]
        if (
            scales.shape != (nr,)
            or np.any(scales <= 0.0)
            or normalized_atol.shape != (nr,)
            or normalized_dual.shape != (nr,)
            or np.any(normalized_atol < 0.0)
            or np.any(normalized_dual < 0.0)
            or np.any(metric < 0.0)
            or not all(
                np.isfinite(value).all()
                for value in (
                    gradients,
                    scales,
                    rhs,
                    normalized_atol,
                    normalized_dual,
                    metric,
                    velocity,
                )
            )
        ):
            raise ValueError("invalid finite coarse physical input")
        send_i = np.concatenate((off, slot_ids, ids, node_owners)).astype(np.int64, copy=False)
        payload: tuple[npt.NDArray[np.float64], ...] = (
            gradients.reshape(-1),
            scales,
            rhs,
            normalized_atol,
            normalized_dual,
            metric.reshape(-1),
            velocity.reshape(-1),
        )
        if warm:
            source = current_velocity if paired else previous_velocity
            assert source is not None
            payload += (source.reshape(3, -1).T[used].reshape(-1),)
        if paired:
            payload += (current_lam,)
        send_f = np.concatenate(payload)
        del payload
        receive_i: npt.NDArray[np.int64] | None
        receive_f: npt.NDArray[np.float64] | None
        gather_i = gather_f = None
        if comm is None:
            receive_i, receive_f = send_i, send_f
        elif rank == 0:
            receive_i, receive_f = np.empty(total_i, np.int64), np.empty(total_f)
            gather_i = (receive_i, *_layout(integer_counts), MPI.INT64_T)
            gather_f = (receive_f, *_layout(real_counts), MPI.DOUBLE)
        else:
            receive_i = receive_f = None
    if comm is not None:
        with ds.opaque_collective(comm, "DC coarse bounded original sparse gather"):
            comm.Gatherv(send_i, gather_i, root=0)
            comm.Gatherv(send_f, gather_f, root=0)
        ds.COMMUNICATION.mpi["Gatherv"] += 2
    with impulse_phase(parallel, "DC coarse complete-component proposal", max_count=2) as refused:
        # Optional native fills consume the same validated local packet in
        # serial and MPI. Absent fills keep the Python preparation path.
        proposal = None
        if rank == 0:
            assert receive_i is not None and receive_f is not None
            proposal = _coordinator(
                receive_i,
                receive_f,
                counts,
                retained,
                solve_coarse,
                budget,
                previous=previous,
                paired=paired,
                solve_dual=solve_dual,
                labels_fill=labels_fill,
                csr_fill=csr_fill,
            )
        refused[0] = float(rank == 0 and proposal is None)
        refused[1] = float(rank == 0 and proposal is _COLD_REQUIRED)
        lam = np.empty(nr)
    if refused[1]:
        return _COLD_REQUIRED
    if refused[0]:
        return None
    with impulse_phase(parallel, "DC coarse multiplier scatter preparation"):
        scatter = None
        visits = 0
        if rank == 0:
            if not isinstance(proposal, tuple):
                raise RuntimeError("missing accepted coarse proposal on the coordinator")
            all_lam, visits = proposal
            if comm is None:
                lam[:] = all_lam
            else:
                scatter = (all_lam, *_layout(counts[:, 0].copy()), MPI.DOUBLE)
    if comm is not None:
        with ds.opaque_collective(comm, "DC coarse original-owner multiplier scatter"):
            comm.Scatterv(scatter, lam, root=0)
        ds.COMMUNICATION.mpi["Scatterv"] += 1
        assert parallel is not None
        visits = int(parallel.maximum(visits))
    with impulse_phase(parallel, "DC coarse original physical stencil publication"):
        impulse = np.empty_like(initial)
        workspace.transpose(lam, impulse)
        if not np.isfinite(impulse).all():
            raise FloatingPointError("nonfinite coarse original nodal impulse")
    if parallel is not None:
        parallel.assemble_vector(impulse)
    with impulse_phase(parallel, "DC coarse original physical KKT", max_count=1) as failed:
        candidate = np.empty_like(initial)
        np.multiply(inverse_mass, impulse, out=candidate)
        np.add(initial, candidate, out=candidate)
        np.copyto(candidate, initial, where=inverse_mass == 0.0)
        if not np.isfinite(candidate).all():
            raise FloatingPointError("nonfinite coarse original velocity update")
        checked = list(workspace.check(candidate, lam))
        failed[0] = float(not checked[0])
        completed = (candidate, lam, checked, visits)
    checked[0] = not bool(failed[0])
    return completed
