"""Contact candidate storage, reply geometry and spatial indexing.

Candidate CSR rows retain query order. Geometry replies use stable face
numbers; owner grouping preserves first-face encounter order. Search and
law owners decide physical eligibility and update pair history.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, slots=True)
class FaceGeometryBatch:
    """Current reply geometry in columns, not topology or history."""

    numbers: np.ndarray
    centers: np.ndarray
    normals: np.ndarray
    edges: np.ndarray
    invalid: np.ndarray
    features: np.ndarray | None = None

    @classmethod
    def from_blocks(cls, blocks: Sequence[tuple[npt.NDArray[Any], ...]]) -> FaceGeometryBatch:
        if not blocks:
            return cls(
                np.empty(0, np.int64),
                np.empty((0, 3)),
                np.empty((0, 3)),
                np.empty(0),
                np.empty(0, bool),
            )
        modes = {len(b) == 6 for b in blocks if len(b[0])}
        if len(modes) > 1:
            raise ValueError("mixed/missing owner feature evidence")
        has_features = True in modes
        normalized = [
            (*b, np.full((len(b[0]), 4, 16), np.nan)) if len(b) == 5 else b for b in blocks
        ]
        ids, centers, normals, edges, invalid, features = (
            np.concatenate(col) for col in zip(*normalized)
        )
        # Repeated IDs retain the last received row across cyclic peers and
        # batches. Numeric ID sorting is only an index, never the winner
        # order.
        numbers, last = np.unique(ids[::-1], return_index=True)
        rows = len(ids) - 1 - last
        return cls(
            numbers,
            centers[rows],
            normals[rows],
            edges[rows],
            invalid[rows],
            features[rows] if has_features else None,
        )

    def _rows(self, numbers: npt.ArrayLike) -> npt.NDArray[np.int64]:
        numbers = np.asarray(numbers, dtype=np.int64)
        rows = np.searchsorted(self.numbers, numbers)
        if np.any(rows >= len(self.numbers)) or not np.array_equal(self.numbers[rows], numbers):
            raise ValueError("contact face has no current geometry")
        return rows

    def take(
        self, numbers: npt.ArrayLike
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.bool_],
    ]:
        rows = self._rows(numbers)
        return self.centers[rows], self.normals[rows], self.edges[rows], self.invalid[rows]

    def __getitem__(self, number: int) -> tuple[Any, ...]:
        # Scalar diagnostic/reference access; production takes an entire
        # batch.
        return tuple(a[0] for a in self.take([number]))

    def feature_rows(
        self, numbers: npt.ArrayLike, *, required: bool = False
    ) -> npt.NDArray[np.float64] | None:
        rows = self._rows(numbers)
        if required and self.features is None:
            if rows.size:
                raise ValueError("missing owner feature evidence")
            # An empty rank still enters the native selector. Its feature
            # contract is a typed empty batch, not missing/nonempty
            # evidence.
            return np.empty((0, 4, 16), dtype=float)
        return None if self.features is None else self.features[rows]


@dataclass(frozen=True, slots=True)
class CandidateRows:
    """CSR indexed by compact local node, empty-support nodes included."""

    offsets: np.ndarray
    faces: np.ndarray

    @classmethod
    def compact(
        cls,
        query_nodes: npt.NDArray[np.int64],
        offsets: npt.NDArray[np.int64],
        faces: npt.NDArray[np.int64],
        nodes: npt.NDArray[np.int64],
    ) -> CandidateRows:
        slots = np.searchsorted(nodes, query_nodes)
        if (
            np.any(slots >= len(nodes))
            or not np.array_equal(nodes[slots], query_nodes)
            or np.any(np.diff(slots) <= 0)
        ):
            raise ValueError("contact query nodes must be unique and in compact order")
        lengths = np.zeros(len(nodes), dtype=np.int64)
        lengths[slots] = np.diff(offsets)
        return cls(np.r_[0, np.cumsum(lengths)], faces)


def owner_groups(
    indices: npt.NDArray[np.int64], counts: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.int64], int, dict[int, tuple[Any, ...]]]:
    """Group unique owner cells by first face encounter, not ID sorting."""
    indices, counts = map(_index_vector, (indices, counts))
    if np.any(counts < 0) or int(sum(map(int, counts))) != len(indices):
        raise ValueError("invalid owner-cell connectivity counts")
    starts = np.r_[0, np.cumsum(counts)]
    supported = np.isin(counts, (8, 6, 4))
    if not np.all(supported):
        # Error messages count distinct unsupported cells, including
        # zero-width rows. Keep their exact tuple identity on this
        # exceptional path only.
        other = len({tuple(indices[starts[i] : starts[i + 1]]) for i in np.flatnonzero(~supported)})
        raise RuntimeError(f"(VALIDITY) {other} owner elements with an unsupported vertex count")
    face_cell = np.empty(len(counts), dtype=np.int64)
    blocks, firsts, total = {}, [], 0
    for width in (8, 6, 4):
        faces = np.flatnonzero(counts == width)
        vertices = indices[starts[faces, None] + np.arange(width)]
        cells, first, inverse = np.unique(vertices, axis=0, return_index=True, return_inverse=True)
        face_cell[faces] = total + inverse
        firsts.append(faces[first])
        blocks[width] = total, cells
        total += len(cells)
    # Unique sorts values; restore the original global first-face
    # encounter.
    encounter = np.argsort(np.concatenate(firsts))
    canonical = np.empty(total, dtype=np.int64)
    canonical[encounter] = np.arange(total)
    groups = {}
    for width, (begin, cells) in blocks.items():
        ids = canonical[begin : begin + len(cells)]
        order = np.argsort(ids)
        groups[width] = ids[order], cells[order]
    return canonical[face_cell], total, groups


@dataclass(frozen=True, slots=True)
class CandidatePool:
    """One contact owner's received candidate IDs, grouped by query in CSR.

    These are search identities, not physical state. Each query keeps its
    received array blocks until packing once; no per-candidate Python
    integers are created on the receive path. Empty query rows remain
    represented.
    """

    nodes: np.ndarray
    offsets: np.ndarray
    faces: np.ndarray

    @classmethod
    def from_blocks(cls, rows: dict) -> CandidatePool:
        nodes = np.asarray(list(rows), dtype=np.int64)
        lengths = [sum(len(block) for block in blocks) for blocks in rows.values()]
        offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
        blocks = [block for group in rows.values() for block in group]
        faces = np.concatenate(blocks) if blocks else np.empty(0, np.int64)
        return cls(nodes, offsets, faces)


def _index_vector(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value)
    if value.ndim != 1 or value.dtype != np.int64 or not value.flags.c_contiguous:
        raise ValueError("candidate indices must be contiguous int64 vectors")
    return value


def pack_candidate_reply(
    candidate_rows: np.ndarray, history_rows: np.ndarray, face_numbers: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the reference outgoing support union and rows' global IDs.

    Required history faces contribute metadata only, not new query
    candidates. Query order/multiplicity is retained; unique support rows
    are ascending.
    """
    candidate_rows, history_rows, face_numbers = map(
        _index_vector, (candidate_rows, history_rows, face_numbers)
    )
    if any(
        np.any(rows < 0) or np.any(rows >= len(face_numbers))
        for rows in (candidate_rows, history_rows)
    ):
        raise ValueError("candidate/history row out of range")
    rows = np.union1d(candidate_rows, history_rows)
    ids = face_numbers[candidate_rows]
    return rows, ids


def remap_candidates(
    offsets: np.ndarray, candidates: np.ndarray, face_numbers: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map global IDs to sorted unique compact face indices (reference)."""
    offsets, candidates, face_numbers = map(_index_vector, (offsets, candidates, face_numbers))
    if (
        not len(offsets)
        or offsets[0] != 0
        or offsets[-1] != len(candidates)
        or np.any(offsets < 0)
        or np.any(offsets > len(candidates))
        or np.any(offsets[1:] < offsets[:-1])
    ):
        raise ValueError("invalid candidate CSR offsets")
    order = np.argsort(face_numbers)
    numbers = face_numbers[order]
    if np.any(numbers[1:] == numbers[:-1]):
        raise ValueError("duplicate compact face ID")
    positions = np.searchsorted(numbers, candidates)
    if np.any(positions >= len(numbers)) or not np.array_equal(numbers[positions], candidates):
        raise ValueError("candidate has no compact face")
    mapped = order[positions]
    rows = [np.unique(mapped[begin:end]) for begin, end in itertools.pairwise(offsets)]
    lengths = np.fromiter((len(row) for row in rows), dtype=np.int64, count=len(rows))
    return (
        np.r_[0, np.cumsum(lengths)],
        np.concatenate(rows) if rows else np.empty(0, dtype=np.int64),
    )


class AABBIndex:
    """Reference median-split BVH: O(faces) storage, no query/face table.

    The C++ bundle supplies the same interface for production-sized
    searches. Query results are sorted by input index to preserve contact
    tie-breaking.
    """

    def __init__(self, lower: npt.NDArray[np.float64], upper: npt.NDArray[np.float64]) -> None:
        self.lower = np.asarray(lower, dtype=float).copy()
        self.upper = np.asarray(upper, dtype=float).copy()
        if (
            self.lower.ndim != 2
            or self.lower.shape[1] != 3
            or self.lower.shape != self.upper.shape
            or not np.isfinite(self.lower).all()
            or not np.isfinite(self.upper).all()
            or np.any(self.lower > self.upper)
        ):
            raise ValueError("invalid contact AABB table")
        self.nodes: list[
            tuple[
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
                npt.NDArray[np.int64] | None,
                int,
                int,
            ]
        ] = []
        if self.lower.shape[0]:
            self._build(np.arange(self.lower.shape[0], dtype=np.int64))

    def _build(self, ids: npt.NDArray[np.int64]) -> int:
        lo, hi = self.lower[ids].min(axis=0), self.upper[ids].max(axis=0)
        at = len(self.nodes)
        # Reserve the parent index before building its children.
        self.nodes.append((lo, hi, ids, -1, -1))
        if ids.size > 16:
            axis = int(np.argmax(hi - lo))
            center = 0.5 * self.lower[ids, axis] + 0.5 * self.upper[ids, axis]
            middle = ids.size // 2
            order = np.argpartition(center, middle)
            left, right = self._build(ids[order[:middle]]), self._build(ids[order[middle:]])
            self.nodes[at] = (lo, hi, None, left, right)
        return at

    def query(
        self, points: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("contact queries must have shape (n,3)")
        if not np.isfinite(points).all():
            raise FloatingPointError("non-finite contact query")
        offsets, result = [0], []
        for p in points:
            found, stack = [], ([0] if self.nodes else [])
            while stack:
                lo, hi, ids, left, right = self.nodes[stack.pop()]
                if np.any(p < lo) or np.any(p > hi):
                    continue
                if ids is None:
                    stack.extend((right, left))
                else:
                    keep = np.all((p >= self.lower[ids]) & (p <= self.upper[ids]), axis=1)
                    found.extend(ids[keep].tolist())
            result.extend(sorted(found))
            offsets.append(len(result))
        return np.asarray(offsets, dtype=np.int64), np.asarray(result, dtype=np.int64)
