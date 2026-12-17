"""Deterministic, rank-summary contact task balancing.

Classify active, retained-tracker and cold populations without fitted
timing weights. The live policy prioritizes active count and caps total
task count; the independent-class quota primitive also supports reference
checks. Only counts and reference centroids are replicated (O(ranks)); task
IDs and histories move directly between workers. This is a workload proxy,
not a promise of wall-time balance.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from imppy.contact.distributed.solver import DistributedContact


def task_classes(runtime: DistributedContact) -> list[npt.NDArray[np.int64]]:
    """Return disjoint classes of the last completed law, as global IDs."""
    state = runtime.state
    classes: list[list[int]] = [[], [], []]  # cold, tracked, active
    local = {int(g): i for i, g in enumerate(runtime.nodes)}
    for g in sorted(runtime.part.assigned_slave_areas):
        n = local.get(g)
        active = n is not None and state.engage["last_active"].get(n) == state.last_step[0]
        tracked = n is not None and (
            n in state.rev_last_face
            or (state.last_master_face[0] is not None and state.last_master_face[0][n] >= 0)
        )
        classes[2 if active else 1 if tracked else 0].append(g)
    return [np.asarray(ids, dtype=np.int64) for ids in classes]


def task_summary(
    runtime: DistributedContact, classes: list[npt.NDArray[np.int64]]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Return fixed-size rank metadata; no current geometry/slave cloud."""
    all_ids = [g for ids in classes for g in ids]

    def reference(ids: list[np.int64] | npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        return np.asarray([runtime.task_metadata[int(g)][1] for g in ids]).reshape(-1, 3)

    fallback = reference(all_ids).mean(axis=0) if all_ids else np.zeros(3)
    centers = np.asarray([reference(ids).mean(axis=0) if len(ids) else fallback for ids in classes])
    counts = np.asarray([len(ids) for ids in classes], dtype=np.int64)
    if not np.all(np.isfinite(centers)):
        raise ValueError("contact balance reference centers must be finite")
    return counts, centers


def summary_packet(
    summary: tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]],
) -> npt.NDArray[np.uint8]:
    """Pack 96 bytes per rank: exact int64 counts, nine float64 values."""
    counts, centers = summary
    return np.concatenate(
        (
            np.asarray(counts, dtype="<i8").view(np.uint8),
            np.asarray(centers, dtype="<f8").ravel().view(np.uint8),
        )
    )


def unpack_summaries(
    packets: npt.NDArray[np.uint8],
) -> list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]]:
    if packets.dtype != np.uint8 or packets.ndim != 2 or packets.shape[1] != 96:
        raise ValueError("invalid contact balance summary packet layout")
    return [
        (
            np.frombuffer(row, dtype="<i8", count=3),
            np.frombuffer(row, dtype="<f8", count=9, offset=24).reshape(3, 3),
        )
        for row in packets
    ]


def transfer_quotas(
    summaries: list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]],
    *,
    active_first: bool = False,
) -> list[tuple[int, int, int, int]]:
    """Return minimal count transfers; keep already-balanced remainders.

    Returns O(ranks) donor/receiver records per class, not a dense rank
    graph. Donor order and distance ties are deterministic. Empty master is
    excluded. active_first equalizes active work, moving secondary tasks
    only to keep the previous maximum total task count from increasing.
    This prevents accumulated cold/tracker overload as the contact
    footprint moves.
    """
    counts = np.asarray([row[0] for row in summaries], dtype=np.int64)
    centers = np.asarray([row[1] for row in summaries], dtype=float)
    size = len(summaries)
    if (
        size < 2
        or counts.shape != (size, 3)
        or centers.shape != (size, 3, 3)
        or np.any(counts < 0)
        or np.any(counts[0])
        or not np.all(np.isfinite(centers))
    ):
        raise ValueError("invalid contact balance rank summaries")
    transfers = []
    for kind in (2,) if active_first else (2, 1, 0):
        values = counts[1:, kind]
        if int(values.max()) - int(values.min()) <= 1:
            continue
        base, remainder = divmod(int(values.sum()), size - 1)
        target = np.full(size - 1, base, dtype=np.int64)
        order = sorted(range(size - 1), key=lambda i: (-int(values[i]), i))
        target[order[:remainder]] += 1
        surplus = values - target
        for donor in sorted(range(size - 1), key=lambda i: (-int(surplus[i]), i)):
            while surplus[donor] > 0:
                receivers = np.flatnonzero(surplus < 0)
                receiver = min(
                    receivers,
                    key=lambda i: (
                        float(np.sum((centers[donor + 1, kind] - centers[i + 1, kind]) ** 2)),
                        int(i),
                    ),
                )
                count = int(min(surplus[donor], -surplus[receiver]))
                transfers.append((donor + 1, int(receiver) + 1, kind, count))
                surplus[donor] -= count
                surplus[receiver] += count
    if active_first:
        limit = int(counts.sum(axis=1).max())
        for donor, receiver, kind, count in transfers:
            counts[donor, kind] -= count
            counts[receiver, kind] += count
        totals = counts.sum(axis=1)
        for donor in range(1, size):
            # Cold tasks first; do not move a retained tracker if an
            # untracked task can meet the same cap. No secondary class
            # quota is imposed.
            for kind in (0, 1):
                while totals[donor] > limit and counts[donor, kind]:
                    receivers = np.flatnonzero(totals[1:] < limit) + 1
                    receiver = min(
                        receivers,
                        key=lambda i: (
                            float(np.sum((centers[donor, kind] - centers[i, kind]) ** 2)),
                            int(i),
                        ),
                    )
                    count = int(
                        min(totals[donor] - limit, limit - totals[receiver], counts[donor, kind])
                    )
                    transfers.append((donor, int(receiver), kind, count))
                    counts[donor, kind] -= count
                    counts[receiver, kind] += count
                    totals[donor] -= count
                    totals[receiver] += count
    return transfers


def select_transfers(
    runtime: DistributedContact,
    classes: list[npt.NDArray[np.int64]],
    summaries: list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]],
    quotas: list[tuple[int, int, int, int]],
) -> dict[int, int]:
    """Select a compact group near the recipient; ties by node ID."""
    available = [ids.copy() for ids in classes]
    destinations: dict[int, int] = {}
    for donor, receiver, kind, count in quotas:
        if donor != runtime.comm.rank:
            continue
        ids = available[kind]
        if not 0 <= count <= len(ids):
            raise ValueError("contact transfer quota exceeds owned work")
        if count == 0:
            continue
        reference = np.asarray([runtime.task_metadata[int(g)][1] for g in ids])
        distance = np.sum((reference - summaries[receiver][1][kind]) ** 2, axis=1)
        order = np.lexsort((ids, distance))
        destinations.update((int(g), receiver) for g in ids[order[:count]])
        available[kind] = ids[order[count:]]
    return destinations
