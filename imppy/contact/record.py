"""Contact evaluation reports, nodal visualization and selection witnesses.

Reporting does not update forces or history. The per-birth record is
rank-local and enabled by output.contact_diagnostics.

The producers (imppy/contact/law.py, nts.py and cpp/execution.hpp
/ lifecycle.hpp, row for row) publish fixed-width rows per live contact
evaluation; ContactRuntime hands the accepted evaluation's rows here
(book_step), with the maps from the evaluation's numbering to the run's
global one (identity in a serial run; the compact view's nodes and faces
under MPI). Kept:
- every admission at a face change (admit), sweep release (release),
  membership flip (flip), lifecycle row (lifecycle), completeness row
  (count), and deleted plate cell (deletion);
- per node a ring of its last RING rejection rows (reason, face, |x - x_c|,
  gap, dip, inside) and its current run of identical rows (start step, |x
  - x_c| at the start, last step) -- snapshotted at every admit row with g0
  > 0 (the law's branch point: g0 = p - min(max(s, 0), p) > 0 iff s < p);
- per release row its cause (the rejection row of its step) and per admit
  / release row its face's reference normal;
- the load-concentration lane: per node the ENFORCED (spring fn > 0)
/ INERT (admitted, p_eff == 0) accepted-evaluation counts, I = sum of the
total normal force x dt over enforced steps, the tangential impulse, the
traction histogram of the enforced pair-steps (log10 total / A_pair,
weighted by total x dt), the first / last enforced time; per plate owner
cell (sorted global vertex ids) of an admitted pair: first admitted / first
enforced time, sum of total x dt. Topology motion/event observations retain
those counts and explicit phase metadata with zero force duration. Cached
live force reuse adds its prospective duration once. These endpoint
force-duration sums are concentration observations, not an exact
reconstruction of the central-difference momentum impulse. Files:
contact_record_rank<r>.npz, rewritten atomically (tmp + rename) every
WRITE_EVERY consumed steps and at the end. Merge policy across ranks: rows
concatenated; per-node counts, I and impulses SUM, traction histograms SUM,
first times MIN, last times MAX, per-cell sums SUM and first times MIN.
"""

import math
import os
from collections import Counter
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.contact import geometry as _geometry
from imppy.fem.fields import as_array

if TYPE_CHECKING:
    from imppy.contact.kernels import ContactKernels
    from imppy.contact.law import ContactLawPoint, PreparedContactPoint
    from imppy.contact.membership import MasterCells
    from imppy.contact.reverse import ReverseProjectionWorkspace
    from imppy.contact.setup import ContactTopology
    from imppy.contact.state import ContactState, HistoryMap
    from imppy.fem.fields import ArrayField


@dataclass(frozen=True, slots=True)
class ForwardPreparationRecord:
    """Borrowed forward-pass rows, counters, witness and reject writer."""

    rows: dict[str, list[Any]] | None
    counts: list[float] | None
    witness: dict[int, list[int]] | None
    captured: frozenset[Any]
    reject: Callable[..., Any]


def restore_passive_counters(
    counters: MutableMapping[str, float],
    before: Mapping[str, float],
    *,
    integers_only: bool = False,
) -> dict[str, int]:
    """Return the passive difference, restoring the saved entries.

    Closest-point statistics mix counts and floating diagnostics; their
    caller selects current Python integers. Filter statistics convert every
    saved key. Failed differencing leaves counters untouched. Extra keys
    are retained.
    """
    result = {
        key: int(counters[key]) - int(before[key])
        for key in before
        if not integers_only or isinstance(counters[key], int)
    }
    counters.update(before)
    return result


def native_passive_search_delta(
    counts: Mapping[str, int], before: Mapping[str, float]
) -> dict[str, int]:
    """Adapt native counts; report maximum growth above the saved level."""
    return {
        key: max(value, counts.get(key, -1)) - value
        if key == "cert_boxes_max"
        else counts.get(key, 0)
        for key, value in before.items()
        if isinstance(value, int)
    }


def forward_search_counts(
    enabled: bool, *, scalar: int, batched: int, ambiguous: int, violations: int
) -> dict[str, int]:
    """Report the four forward-search counts, using zeros when disabled."""
    return {
        "hyb_scalar": scalar if enabled else 0,
        "hyb_batched": batched if enabled else 0,
        "hyb_ambiguous": ambiguous if enabled else 0,
        "hyb_violation": violations if enabled else 0,
    }


def master_face_diagnostics(
    forward: bool,
    reverse: bool,
    opposite: bool,
    *,
    forward_validity: dict[str, int],
    reverse_validity: dict[str, int],
    forward_flips: int,
    reverse_flips: int,
    closest_point: dict[str, int],
    deep: int,
    candidate_invalid: int,
    rev_filter: dict[str, int],
) -> dict[str, dict[str, dict[Any, Any] | int] | int]:
    """Report the selected master side and isolated opposite-side search.

    Forward selects plate masters; reverse selects projectile masters.
    Copies detach the reporting dictionaries, preserving their values and
    key order. These counts describe the evaluation; they do not decide
    pair admission.
    """
    return {
        "face_inverted": int(forward_flips) if forward else int(reverse_flips) if reverse else 0,
        "validity": dict(forward_validity)
        if forward
        else dict(reverse_validity)
        if reverse
        else {},
        "opposite_diagnostic": {
            "validity": dict(reverse_validity if forward else forward_validity),
            "gross_flip": int(reverse_flips if forward else forward_flips),
            "closest_point": dict(closest_point),
            "deep": deep,
            "candidate_invalid": candidate_invalid,
            "rev_filter": dict(rev_filter),
        }
        if opposite
        else {},
    }


def fill_nodal_visualization(
    penH1: "ArrayField",
    maskH1: "ArrayField",
    reactH1: "ArrayField",
    forward: list[
        tuple[
            int,
            int,
            float,
            npt.NDArray[np.float64],
            list[Any],
            npt.NDArray[np.float64],
            float,
            npt.NDArray[np.float64],
        ]
    ],
    reverse: list[tuple[int, int, float, npt.NDArray[np.float64]]],
    reverse_faces: list[list[int]],
    *,
    stride: int,
) -> None:
    """Fill fields from committed pair rows without another search.

    Forward rows assign slave values and mark positive interpolation
    shares; reverse rows accumulate slave reactions and mark all master
    vertices. Field views are written in place at the caller's output
    phase.
    """
    pen_arr = as_array(penH1.vec)
    mask_arr = as_array(maskH1.vec)
    react_arr = as_array(reactH1.vec)
    pen_arr[:] = 0.0
    mask_arr[:] = 0.0
    react_arr[:] = 0.0
    for node, face, penetration, normal, vertices, weights, area, force in forward:
        if node < pen_arr.shape[0]:
            pen_arr[node] = penetration
            mask_arr[node] = 1.0
        if node + 2 * stride < react_arr.shape[0]:
            react_arr[node] = force[0]
            react_arr[node + stride] = force[1]
            react_arr[node + 2 * stride] = force[2]
        for j, vertex in enumerate(vertices):
            if float(weights[j]) <= 1e-10:
                continue
            if vertex < mask_arr.shape[0]:
                mask_arr[vertex] = 1.0
    for node, face, penetration, force in reverse:
        if node < pen_arr.shape[0]:
            pen_arr[node] = max(pen_arr[node], penetration)
            mask_arr[node] = 1.0
        if node + 2 * stride < react_arr.shape[0]:
            react_arr[node] += force[0]
            react_arr[node + stride] += force[1]
            react_arr[node + 2 * stride] += force[2]
        for vertex in reverse_faces[face]:
            if vertex < mask_arr.shape[0]:
                mask_arr[vertex] = 1.0


RING = 50
WRITE_EVERY = 500
WIDTH = {
    "admit": 33,
    "release": 14,
    "reject": 14,
    "flip": 10,
    "pair": 14,
    "count": 16,
    "lifecycle": 13,
    "deletion": 12,
    "select": 59,
    "lane": 15,
    "motion": 7,
    "sel": 3,
    "active": 1,
    "query": 15,
    "fselect": 33,
    "fcensus": 12,
    "frelease": 20,
}
# A force evaluation publishes these kinds in this order. Surface lifecycle
# and deletion rows are produced separately, with the same WIDTH contract.
EVALUATION_KINDS = (
    "admit",
    "release",
    "reject",
    "flip",
    "pair",
    "count",
    "fselect",
    "fcensus",
    "frelease",
    "select",
    "lane",
    "motion",
    "sel",
    "active",
    "query",
)
EVALUATION_WIDTH = {kind: WIDTH[kind] for kind in EVALUATION_KINDS}
# caps per run and rank; the overflow is counted
WITNESS_CAPS = {"select": 200000, "lane": 1000000}
# Snapshot quotas per run and rank, by trigger class (48 in all).
SNAPSHOT_QUOTA = {
    "inside_filter_keep": 16,
    "blocked": 8,
    "deep_inside": 8,
    "offset_birth": 8,
    "dead_or_floor": 8,
}
# the columns holding node ids / face ids / vertex ids, per row kind
# (translated to global numbering under MPI)
NODE_COLUMNS = {
    "admit": (1,),
    "release": (1,),
    "reject": (1,),
    "flip": (1,),
    "pair": (1,),
    "lifecycle": (1,),
    "select": (1,),
    "lane": (1,),
    "sel": (0,),
    "query": (1,),
    "fselect": (1,),
    "frelease": (1,),
}
FACE_COLUMNS = {
    "admit": (4, 5),
    "release": (3,),
    "reject": (4,),
    "flip": (2,),
    "pair": (3,),
    "lifecycle": (4,),
    "select": (15, 27, 29, 31, 35, 40),
    "lane": (2,),
    "sel": (1,),
    "active": (0,),
    "query": (12,),
    "fselect": (10, 19),
}
VERTEX_COLUMNS = {
    "admit": range(7, 11),
    "release": range(4, 8),
    "reject": range(5, 9),
    "pair": range(4, 8),
    "lifecycle": range(5, 9),
    "select": range(47, 51),
    "fselect": tuple(range(11, 15)) + tuple(range(20, 24)),
}
# Forward selection bits are shared by the Python producer and the sink.
# FALLBACK and CAPTURED are qualifiers, outside the six trigger classes.
FW_FACE_SWITCH, FW_GRAZING_LOADED, FW_HYST, FW_FAR, FW_ELIG, FW_FAR_FAIL, FW_FALLBACK = (
    1,
    2,
    4,
    8,
    16,
    32,
    64,
)
FW_TRIGGERS = FW_FACE_SWITCH | FW_GRAZING_LOADED | FW_HYST | FW_FAR | FW_ELIG | FW_FAR_FAIL
FW_CAPTURED = 128
FORWARD_REASON_CODE = {"grazing": 0, "cone": 1, "deep": 2, "ok": 3}
# The fselect trigger classes, each with its own quota per run and rank
# -- storage bounds, not numerical tolerances. A row is kept if any of its
# classes has quota left. Per class: 'kept' the quota charged, 'overflow'
# the rows of that class arriving after its quota was spent (some kept
# through another class: overflow is not rows lost), 'dropped' the rows of
# that class actually lost
FSELECT_CLASSES = (
    ("face_switch", FW_FACE_SWITCH),
    ("grazing_loaded", FW_GRAZING_LOADED),
    ("hyst_kept", FW_HYST),
    ("far_nearer", FW_FAR),
    ("elig_fail", FW_ELIG),
    ("far_fail", FW_FAR_FAIL),
)
FSELECT_CENSUS_BITS = (*tuple(bit for _, bit in FSELECT_CLASSES), FW_FALLBACK)
FSELECT_QUOTA = {name: 20000 for name, _ in FSELECT_CLASSES}
# A CAPTURED node's row (FW_CAPTURED, a qualifier) charges the quotas
# exactly as without the bit -- fw_quota is byte-identical with the capture
# on or off -- and is kept whatever they say: 'dropped' counts the rows the
# QUOTAS would have lost (a captured one is stored all the same, kept_by
# 1); the quotas are a storage budget (20000 per class: 6 classes <= 32.6
# MB), no reading depends on a quota-subject row; a class's
# first_overflow_step bounds any claim that its event was absent (valid
# only before it)
FCENSUS_COLUMNS = (
    "step",
    "pass",
    "queries",
    "face_switch",
    "grazing_loaded",
    "hyst_kept",
    "far_nearer",
    "elig_fail",
    "far_fail",
    "fallback",
    "track_reset",
    "global_path",
)
RING_COLUMNS = (0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
HIST_LO, HIST_HI, HIST_BINS = 6.0, 13.0, 140  # log10 traction [Pa], 0.05-decade bins
NODE_FIELDS = (
    "enforced_n",
    "inert_n",
    "admitted_n",
    "clipped_n",
    "impulse_n",
    "impulse_t",
    "traction_max",
    "t_first_enforced",
    "t_last_enforced",
    "pass",
)
TOPOLOGY_PHASES = ("topology_motion", "topology_event")

_WITNESS_LANES_PER_EVENT = 64
_W_FILTER, _W_KEEP, _W_GRAZING, _W_HANDOVER, _W_BLOCKED = 1, 2, 4, 8, 16


@dataclass(slots=True)
class ReverseSelectionEvidence:
    """The six diagnostic buffers of one recorded reverse-search window."""

    status: np.ndarray
    raw: np.ndarray
    raw_set: np.ndarray
    bound: np.ndarray
    flagged: np.ndarray
    blockers: dict


def witness_signature(loops: list[list[int]]) -> float:
    """Return FNV-1a 64 over the canonical vertex loops, low 52 bits."""
    canonical = []
    for loop in loops:
        c = [int(v) for v in loop]
        if c:
            k = c.index(min(c))
            c = c[k:] + c[:k]
        canonical.append(c)
    canonical.sort()
    h = 1469598103934665603
    mask = (1 << 64) - 1

    def mix(value: int) -> None:
        nonlocal h
        v = value & mask
        for b in range(8):
            h ^= (v >> (8 * b)) & 0xFF
            h = (h * 1099511628211) & mask

    for c in canonical:
        mix(len(c))
        for v in c:
            mix(v)
    return float(h & ((1 << 52) - 1))


class SelectionWitness:
    """Rows for one live reverse-selection evaluation; no projection work.

    Read the selection's existing lanes; never evaluate a lane or touch its
    closest-point statistics. Membership queries are uncounted. The native
    mirror is cpp/reverse.hpp ReverseWitness, row for row.
    """

    def __init__(
        self,
        step: int,
        previous: npt.NDArray[np.float64] | None,
        active_loops: list[list[int]],
        engaged: Callable[..., Any],
    ) -> None:
        self.step = float(step)
        self.previous = previous
        self.lane: list[list[float]]
        self.query: list[list[float]]
        self.sel: list[tuple[float, ...]]
        self.select: list[list[float]]
        self.select, self.lane, self.sel, self.query = [], [], [], []
        self.dead = 0
        self.active_sets = {tuple(sorted(int(v) for v in loop)) for loop in active_loops}
        self.engaged = engaged

    def publish(
        self,
        rows: dict[str, Any],
        *,
        step: int,
        coordinates: npt.NDArray[np.float64],
        previous: npt.NDArray[np.float64] | None,
        loops: list[list[int]],
        active_faces: npt.NDArray[np.int64],
        active_count: int,
        floor_count: Callable[..., Any],
    ) -> None:
        """Append the reverse motion row and selection buffers in order.

        previous is the caller's endpoint view read after selection.
        Ordered loops and buffers are borrowed. floor_count is a
        reporting-only sampler, evaluated after motion and before
        dead-count/signature conversion. Partial appends are left to the
        caller's rollback transaction.
        """
        moved = np.nan
        if previous is not None and len(previous) == len(coordinates) and len(loops):
            vertices = np.concatenate([np.asarray(loop, dtype=np.int64) for loop in loops])
            displacement = coordinates[vertices] - previous[vertices]
            moved = float(
                np.max(
                    np.sqrt(
                        displacement[:, 0] * displacement[:, 0]
                        + displacement[:, 1] * displacement[:, 1]
                        + displacement[:, 2] * displacement[:, 2]
                    )
                )
            )
        rows["motion"].append(
            (
                float(step),
                1.0,
                moved,
                float(active_count),
                float(floor_count()),
                float(self.dead),
                witness_signature(loops),
            )
        )
        rows["select"] += self.select
        rows["lane"] += self.lane
        rows["sel"] += self.sel
        rows["query"] += self.query
        rows["active"] += [(float(f),) for f in (active_faces if active_count > 0 else ())]

    def dead_blocker(self, patch: tuple[int, int, int, int] | tuple[int, int, int]) -> bool:
        return tuple(sorted(int(v) for v in patch)) not in self.active_sets

    @staticmethod
    def new_window(size: int) -> "ReverseSelectionEvidence":
        """Allocate diagnostics only when enabled and non-partial."""
        return ReverseSelectionEvidence(
            np.full(size, -1, dtype=np.int64),
            np.full(size, np.inf),
            np.zeros(size, dtype=bool),
            np.full(size, np.nan),
            np.zeros(size, dtype=bool),
            {},
        )

    @staticmethod
    def _membership_code(answer: int) -> int:
        return 1 if answer == 1 else 0 if answer == 0 else 2

    def _record_query(
        self,
        node: int,
        i: int,
        points: npt.NDArray[np.float64],
        entry_normal: npt.NDArray[np.float64] | None,
        previous_face: int,
        custody: dict[int, bool] | None,
    ) -> list[float]:
        """Append query inputs before any uncounted membership query."""
        prev = self.previous
        q = [np.nan] * WIDTH["query"]
        q[0], q[1] = self.step, float(node)
        for d in range(3):
            q[2 + d] = float(points[i][d])
            if prev is not None and len(prev) > node:
                q[5 + d] = float(prev[node][d])
        q[8] = 0.0 if entry_normal is None else 1.0
        if entry_normal is not None:
            for d in range(3):
                q[9 + d] = float(entry_normal[d])
        q[12] = float(previous_face)
        q[13] = 1.0 if (custody is not None and custody.get(node, False)) else 0.0
        q[14] = 1.0 if self.engaged(node) else 0.0
        self.query.append(q)
        return q

    def _record_candidates(
        self,
        workspace: "ReverseProjectionWorkspace",
        evidence: "ReverseSelectionEvidence",
        *,
        i: int,
        node: int,
        count: int,
        priority: tuple[int, int, int, int, int],
        entry_normal: npt.NDArray[np.float64] | None,
        rejected: npt.NDArray[np.bool_],
        lower: npt.NDArray[np.float64] | None,
        is_shared_feature: Callable[..., Any],
    ) -> int:
        """Append capped rows by priority; return the uncapped count."""
        base = i * workspace.K
        order, taken = [], set()
        for j in priority:
            if j < count and j not in taken and evidence.status[base + j] != 0:
                taken.add(j)
                order.append(j)
        order += [j for j in range(count) if j not in taken and evidence.status[base + j] != 0]
        written = len(order)
        for j in order[:_WITNESS_LANES_PER_EVENT]:
            t = base + j
            ok = bool(np.isfinite(evidence.raw[t]))
            a = [np.nan] * WIDTH["lane"]
            a[0], a[1], a[2], a[3] = (
                self.step,
                float(node),
                float(workspace.bmel_active_arr[workspace.C[i, j]]),
                float(evidence.status[t]),
            )
            if lower is not None:
                a[4] = float(lower[i, j])
            a[5] = float(evidence.raw[t])
            if ok:
                a[6] = float(workspace.gap_flat[t])
                if entry_normal is not None:
                    a[7] = float(np.einsum("d,d->", workspace.n_flat[t], entry_normal))
            a[8] = 1.0 if (bool(rejected[i, j]) and ok) else 0.0
            a[9] = 1.0 if evidence.flagged[t] else 0.0
            a[10] = 1.0 if (ok and is_shared_feature(workspace.weights(i, j))) else 0.0
            if ok and np.isfinite(workspace.xieta_flat[t][0]):
                a[11], a[12] = float(workspace.xieta_flat[t][0]), float(workspace.xieta_flat[t][1])
            bl = evidence.blockers.get(t)
            if bl is not None:
                a[13], a[14] = float(bl["other2"]), (1.0 if self.dead_blocker(bl["patch"]) else 0.0)
            else:
                a[14] = -1.0
            self.lane.append(a)
        return written

    def record_reverse(
        self,
        i: int,
        chosen: int,
        reason: int,
        chosen_gap: float,
        final: tuple[Any, ...] | None,
        t_final: int | None,
        consulted: bool,
        replaced: bool,
        flipped: bool,
        *,
        workspace: "ReverseProjectionWorkspace",
        rows: list[npt.NDArray[np.int64]],
        nodes: npt.NDArray[np.int64],
        evidence: "ReverseSelectionEvidence",
        filtered: npt.NDArray[np.float64],
        filtered_min: npt.NDArray[np.int64],
        plain_min: npt.NDArray[np.int64],
        use_filtered: npt.NDArray[np.bool_],
        rejected: npt.NDArray[np.bool_],
        feature_choice: npt.NDArray[np.bool_],
        previous_faces: "HistoryMap[int]",
        entry_normals: "HistoryMap[int]",
        custody: dict[int, bool] | None,
        membership: "MasterCells | None",
        lower: npt.NDArray[np.float64] | None,
        active: set[int],
        is_shared_feature: Callable[..., Any],
    ) -> None:
        """Publish query, selection and candidate rows in original order.

        Window inputs are borrowed, including live projection/evidence
        arrays. Bind them once after selection; each call supplies only its
        decision. No history, force, eligibility or projection state is
        changed here.
        """
        node = int(nodes[i])
        L = len(rows[i])
        base = i * workspace.K
        e, d2e, pruned_lower = L, np.inf, np.inf
        n_finite = n_pruned = n_nonfinite = n_inel = n_rej = 0
        for j in range(L):
            t = base + j
            if evidence.status[t] == 0:
                n_pruned += 1
                pruned_lower = min(pruned_lower, float(evidence.bound[t]))
                continue
            if not evidence.raw_set[t]:
                evidence.raw[t], evidence.raw_set[t] = workspace.d2_flat[t], True
            if evidence.status[t] != 3:
                evidence.status[t] = 1 if np.isfinite(workspace.d2_flat[t]) else 2
            n_finite += int(evidence.status[t] == 1)
            n_nonfinite += int(evidence.status[t] == 2)
            n_inel += int(evidence.status[t] == 3)
            n_rej += int(bool(rejected[i, j]) and np.isfinite(evidence.raw[t]))
            if evidence.raw[t] < d2e:
                d2e, e = float(evidence.raw[t]), j
        k, b0 = int(plain_min[i]), int(filtered_min[i])
        d2k, d2b0 = float(workspace.d2_flat[base + k]), float(filtered[i, b0])
        d2w = float(workspace.d2_flat[base + chosen])
        final_face = -1 if final is None else int(final[4])
        previous = previous_faces.get(node, -1)
        columns = np.where(workspace.bmel_active_arr[workspace.C[i, :L]] == previous)[0]
        pj = int(columns[0]) if columns.size else L
        cert, bits = -1, 0
        en = entry_normals.get(node)
        q = self._record_query(node, i, workspace.Xs, en, previous, custody)
        if use_filtered[i] and filtered_min[i] != plain_min[i]:
            bits |= _W_FILTER
        if reason >= 2 and chosen != k:
            bits |= _W_KEEP
        if consulted:
            if membership is None:
                raise ValueError("membership was consulted without a live cell set")
            cert = self._membership_code(membership.classify(workspace.Xs[i], count=False))
            if cert != 0:
                bits |= _W_GRAZING
        if q[14] and pj < L and np.isfinite(evidence.raw[base + pj]) and final_face != previous:
            bits |= _W_HANDOVER
        if (
            e < L
            and evidence.status[base + e] == 3
            and not (d2k <= d2e + evidence.blockers[base + e]["allowance"])
        ):
            bits |= _W_BLOCKED
        if bits:
            if cert < 0 and membership is not None:
                cert = self._membership_code(membership.classify(workspace.Xs[i], count=False))
            aabb = float(np.min(lower[i])) if lower is not None else np.nan
            ties = int(sum(1 for j in range(L) if workspace.d2_flat[base + j] == d2w))
            blk = evidence.blockers.get(base + e) if e < L else None
            r = [np.nan] * WIDTH["select"]
            r[0], r[1], r[2], r[3] = self.step, float(node), 1.0, float(bits)
            r[4:14] = q[2:12]
            r[14] = 1.0 if use_filtered[i] else 0.0
            r[15], r[16] = q[12], 1.0 if pj < L else 0.0
            r[17] = 1.0 if previous in active else 0.0
            r[18], r[19] = q[14], q[13]
            r[20], r[21], r[22], r[23], r[24] = (
                float(len(workspace.bmel_active_arr)),
                float(L),
                float(n_finite),
                float(n_pruned),
                float(n_nonfinite),
            )
            r[25], r[26] = float(n_inel), float(n_rej)
            r[27] = float(workspace.bmel_active_arr[workspace.C[i, e]]) if e < L else -1.0
            r[28] = d2e
            r[29] = (
                float(workspace.bmel_active_arr[workspace.C[i, k]]) if np.isfinite(d2k) else -1.0
            )
            r[30] = d2k
            r[31] = (
                float(workspace.bmel_active_arr[workspace.C[i, b0]]) if np.isfinite(d2b0) else -1.0
            )
            r[32] = d2b0
            r[33] = float(evidence.raw[base + pj]) if pj < L else np.nan
            r[34] = (
                (1.0 if (bool(rejected[i, pj]) and np.isfinite(evidence.raw[base + pj])) else 0.0)
                if pj < L
                else -1.0
            )
            r[35], r[36], r[37], r[38] = (
                float(workspace.bmel_active_arr[workspace.C[i, chosen]]),
                d2w,
                float(chosen_gap),
                float(reason),
            )
            r[39] = 1.0 if feature_choice[i] else 0.0
            r[40] = float(final_face)
            if final is not None:
                r[41], r[42] = float(final[0]), float(final[6])
            r[43], r[44] = (1.0 if replaced else 0.0), (1.0 if flipped else 0.0)
            r[45] = float(ties)
            r[46] = 1.0 if (pj < L and workspace.d2_flat[base + pj] == d2w) else 0.0
            patch = list(blk["patch"]) if blk is not None else []
            for v in range(4):
                r[47 + v] = float(patch[v]) if v < len(patch) else -1.0
            if blk is not None:
                r[51], r[52], r[53] = (
                    float(blk["other2"]),
                    (1.0 if self.dead_blocker(blk["patch"]) else 0.0),
                    float(blk["allowance"]),
                )
            else:
                r[52] = -1.0
            r[54], r[55], r[56] = aabb, pruned_lower, float(cert)
            r[57] = (
                float(membership.hull_contains(workspace.Xs[i])) if membership is not None else -1.0
            )
            written = self._record_candidates(
                workspace,
                evidence,
                i=i,
                node=node,
                count=L,
                priority=(e, k, chosen, b0, pj),
                entry_normal=en,
                rejected=rejected,
                lower=lower,
                is_shared_feature=is_shared_feature,
            )
            r[58] = float(max(written - _WITNESS_LANES_PER_EVENT, 0))
            self.select.append(r)
        if final is not None:
            self.sel.append((float(node), float(final_face), float(workspace.d2_flat[t_final])))


def vertex_slots(
    verts: Sequence[int | np.int64] | npt.NDArray[np.int64] | None,
) -> tuple[float, ...]:
    """Return a face's vertex IDs in four record slots, padded with -1."""
    ids = [] if verts is None else [float(v) for v in verts]
    return tuple(ids[:4]) + (-1.0,) * (4 - min(len(ids), 4))


_RELEASE_LANE_CODE = {
    None: 0,
    "overlap": 1,
    "passive": 2,
    "unclassified": 3,
    "transfer_loaded": 4,
    "deletion": 5,
}


def _release_vector3(value: npt.ArrayLike | None) -> tuple[float, ...]:
    return (
        tuple(float(a) for a in np.asarray(value, dtype=float).ravel()[:3])
        if value is not None
        else (float("nan"),) * 3
    )


def append_forward_release(
    rows: list[tuple[float, ...]],
    state: "ContactState",
    step: int,
    node: int,
    deactivation: tuple[
        str | None,
        float,
        npt.NDArray[np.float64] | None,
        npt.NDArray[np.float64],
        npt.NDArray[np.float64] | None,
        float | None,
        int,
    ],
    coordinates: npt.NDArray[np.float64],
) -> None:
    """Record classified pass-0 closure operands before state changes.

    Deactivation supplies (lane, excess, master, slave, normal, raw,
    source). The saved face's checked Newell normal is a reporting value
    only.
    """
    lane, excess, master, slave, normal, raw, source = deactivation
    verts, g0 = state.engage["verts"].get(node), state.engage["g0"].get(node)
    previous_normal = (
        _geometry._polygon_normal_newell_checked(coordinates[np.asarray(verts, dtype=np.int64)])
        if verts is not None and all(0 <= int(v) < len(coordinates) for v in verts)
        else None
    )
    rows.append(
        (
            float(step),
            float(node),
            0.0,
            float(_RELEASE_LANE_CODE[lane]),
            float(excess),
            float("nan") if raw is None else float(raw),
            float("nan") if g0 is None else float(g0),
            *_release_vector3(master),
            *_release_vector3(slave),
            *_release_vector3(normal),
            float(source),
            *_release_vector3(previous_normal),
        )
    )


def append_release(
    rows: list[tuple[float, ...]],
    state: "ContactState",
    step: int,
    node: int,
    lane: str | None,
    excess: float,
) -> None:
    """Read the episode's 14-column release row before closure pops it."""
    engage = state.engage
    face, g0 = engage["face"].get(node), engage["g0"].get(node)
    rows.append(
        (
            float(step),
            float(node),
            1.0 if node in state.rev_last_face else 0.0,
            -2.0 if face is None else float(face),
            *vertex_slots(engage["verts"].get(node)),
            float(engage["g"].get(node, 0.0)),
            float("nan") if g0 is None else float(g0),
            float(engage["fn_prev"].get(node, 0.0)),
            float(_RELEASE_LANE_CODE[lane]),
            float(excess),
            float(engage["last_active"].get(node, -1)),
        )
    )


def lifecycle_row(state: "ContactState", step: int, node: int, action: int) -> tuple[float, ...]:
    """Twelve-column episode row; the surface publisher inserts its pass.

    Read before closure, transfer or departure. Action and pass are
    separate columns with separate meanings; the release layout remains
    distinct.
    """
    engage = state.engage
    face, g0 = engage["face"].get(node), engage["g0"].get(node)
    return (
        float(step),
        float(node),
        float(action),
        -2.0 if face is None else float(face),
        *vertex_slots(engage["verts"].get(node)),
        float(engage["g"].get(node, 0.0)),
        float("nan") if g0 is None else float(g0),
        float(engage["fn_prev"].get(node, 0.0)),
        float(engage["last_active"].get(node, -1)),
    )


def append_deferred_release(
    rows: dict[str, list[Any]],
    engage: "dict[str, HistoryMap[int]]",
    topo: "ContactTopology",
    coordinates: npt.NDArray[np.float64],
    *,
    step: int,
    node: int,
) -> None:
    """Record an outside body-episode handoff; no dead-face geometry."""
    rows["release"].append(
        (
            float(step),
            float(node),
            0.0 if node in topo.bullet_verts_all else 1.0,
            -1.0,
            *vertex_slots(engage["verts"].get(node)),
            float(engage["g"].get(node, 0.0)),
            float(engage["g0"].get(node, float("nan"))),
            float(engage["fn_prev"].get(node, 0.0)),
            5.0,
            float(engage["g"].get(node, 0.0)),
            float(engage["last_active"].get(node, -1)),
        )
    )
    if node in topo.bullet_verts_all:
        rows["frelease"].append(
            (
                float(step),
                float(node),
                0.0,
                5.0,
                float(engage["g"].get(node, 0.0)),
                float("nan"),
                float(engage["g0"].get(node, float("nan"))),
            )
            + (float("nan"),) * 3
            + tuple(float(x) for x in coordinates[node])
            + (float("nan"),) * 3
            + (0.0,)
            + (float("nan"),) * 3
        )


def forward_selection_row(
    node: int,
    witness: list[int] | None,
    face: int,
    vertices: Sequence[int | np.int64],
    weights: npt.ArrayLike,
    distance2: float,
    grace: bool,
    *,
    step: int,
    engage: "dict[str, HistoryMap[int]]",
) -> list[float]:
    """Record the resolved choice and grace-valid episode before admission.

    A face switch means the vertex sets differ. The returned list is
    completed at the admission decision or published as it stands after an
    early exit. History is read only; missing decisions retain their NaN/-1
    placeholders.
    """
    witness = witness if witness is not None else [0, 0, 0, 0, 0, 0]
    previous_face = int(engage["face"].get(node, -1)) if grace else -1
    previous_vertices = engage["verts"].get(node) if previous_face >= 0 else None
    face = int(face)
    selected = sorted(int(v) for v in vertices) if face >= 0 and vertices is not None else None
    switch = int(
        selected is not None
        and previous_vertices is not None
        and selected != sorted(int(v) for v in previous_vertices)
    )
    positive_weights = (
        int(sum(1 for v in np.asarray(weights, dtype=float).ravel() if v > 0.0))
        if face >= 0 and weights is not None
        else 0
    )
    bits = (
        (FW_FACE_SWITCH if switch else 0)
        | (FW_HYST if witness[0] >= 1 else 0)
        | (FW_FAR if witness[1] >= 1 else 0)
        | (FW_ELIG if witness[3] == 1 else 0)
        | (FW_FAR_FAIL if witness[2] == 1 else 0)
        | (FW_FALLBACK if witness[5] else 0)
    )
    nan = math.nan
    return (
        [float(step), float(node), 0.0, float(bits)]
        + [float(v) for v in witness]
        + [float(face)]
        + list(vertex_slots(vertices) if face >= 0 and vertices is not None else (-1.0,) * 4)
        + [
            float(distance2) if face >= 0 else nan,
            nan,
            nan,
            float(positive_weights),
            float(previous_face),
        ]
        + list(vertex_slots(previous_vertices) if previous_vertices is not None else (-1.0,) * 4)
        + [float(engage["fn_prev"].get(node, 0.0)), -1.0]
        + [nan] * 6
        + [-1.0]
    )


def complete_forward_selection(
    row: list[float],
    reason: str,
    gap: float,
    dip: float,
    old_point: npt.ArrayLike | None,
    old_normal: npt.ArrayLike | None,
) -> None:
    """Add the admission operands in the original partial-update order.

    The final column reports degeneracy of the previous face's checked
    Newell normal. This diagnostic never changes admission or physical pair
    history.
    """
    code = FORWARD_REASON_CODE[reason]
    row[16], row[17], row[25] = float(gap), float(dip), float(code)
    if code == 0 and row[24] > 0.0:
        row[3] = float(int(row[3]) | FW_GRAZING_LOADED)
    if old_point is not None:
        row[26:29] = [float(v) for v in np.asarray(old_point, dtype=float).ravel()[:3]]
        # Match the native witness. The fallback axis is for display only.
        normal = (0.0, 0.0, 1.0) if old_normal is None else old_normal
        row[29:32] = [float(v) for v in np.asarray(normal, dtype=float).ravel()[:3]]
        row[32] = float(old_normal is None)


def emit_forward_selection(
    row: list[float], census: list[int] | None, *, rows: list[Any] | None, captured: frozenset[Any]
) -> None:
    """Count every query; publish triggered/captured rows before quotas."""
    if census is None or rows is None:
        raise ValueError("forward selection records require counters and row storage")
    bits = int(row[3])
    census[0] += 1
    for k, bit in enumerate(FSELECT_CENSUS_BITS):
        census[1 + k] += int(bool(bits & bit))
    keep_capture = int(row[1]) in captured
    if keep_capture:
        row[3] = float(bits | FW_CAPTURED)
    if bits & FW_TRIGGERS or keep_capture:
        rows.append(tuple(row))


def append_surface_lifecycle(
    record: list[Any],
    history_rows: list[tuple[float, ...]],
    step: int,
    *,
    pair_pass: int,
    slave_pass: int,
    current_slaves: list[int] | None,
    previous_slaves: set[int],
    added_faces: npt.ArrayLike,
    loops: tuple[tuple[int, ...], ...],
) -> None:
    """Append history changes, entering slaves, then exposed master faces.

    History producers supply twelve columns without the pass:
    closed/transferred pairs (actions 0/1) use pair_pass; departed slaves
    use slave_pass. Entry (action 3) and exposed-face (action 4) rows use
    the same thirteen-column layout. None for current_slaves suppresses
    entries for an inactive slave role.
    """
    for row in history_rows:
        row = tuple(float(value) for value in row)
        record.append((*row[:2], float(pair_pass if row[2] < 2 else slave_pass), *row[2:]))
    if current_slaves is not None:
        for node in sorted(set(current_slaves) - previous_slaves):
            record.append(
                (float(step), float(node), float(slave_pass), 3.0, -2.0)
                + (-1.0,) * 4
                + (float("nan"),) * 3
                + (-1.0,)
            )
    for face in np.asarray(added_faces, dtype=np.int64):
        record.append(
            (float(step), -1.0, float(pair_pass), 4.0, float(face))
            + vertex_slots(loops[int(face)])
            + (float("nan"),) * 3
            + (-1.0,)
        )


def admission_row(
    *,
    step: int,
    node: int,
    reverse: bool,
    born: bool,
    onset: bool,
    face: int,
    previous_face: int | None,
    closed_at: tuple[int, float] | None,
    vertices: Sequence[int | np.int64],
    raw_penetration: float,
    swept: float,
    raw_approach: float,
    old_approach: float,
    old_raw_approach: float,
    old_gap: float,
    penetration: float,
    old_offset: float | None,
    offset: float,
    normal: npt.NDArray[np.float64],
    frame_bound: float,
    inside: bool = False,
) -> list[float]:
    """Return the 33-column pre-law witness for either admitted direction.

    Kinds 0--3 mean fresh, re-birth in grace, live switch and re-admission
    after a body episode. Force/work slots are completed by
    commit_pair_record. The producer owns admission and history updates;
    this only formats a row.
    """
    nan = float("nan")
    return (
        [
            float(step),
            float(node),
            float(reverse),
            0.0 if born else 1.0 if onset else 3.0 if previous_face == -1 else 2.0,
            float(face),
            -2.0 if previous_face is None else float(previous_face),
            float(closed_at[0]) if closed_at is not None else -1.0,
        ]
        + list(vertex_slots(vertices))
        + [
            float(raw_penetration),
            float(swept),
            raw_approach,
            old_approach,
            old_raw_approach,
            old_gap,
            float(penetration),
            nan if old_offset is None else float(old_offset),
            float(offset),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            frame_bound,
        ]
        + [float(x) for x in normal]
        + [nan] * 3
        + [1.0 if inside else 0.0]
    )


def commit_pair_record(
    rec: dict[str, list[tuple[Any, ...]]],
    point: "PreparedContactPoint",
    law: "ContactLawPoint",
    fn_prev: float,
    r_weight: float,
    step: int,
    pss: int,
    kernels: "ContactKernels",
    *,
    area_report: float | None = None,
) -> None:
    """Complete admission witness and pair row after history accounting.

    The frame remainder is 1/2 (fn_prev e_old + fn e). Include its old term
    only when a positive previous force and finite old operands exist.
    """
    fn, total = float(law.spring), float(law.total_normal)
    if point.record is not None:
        a = list(point.record)
        a[20], a[21], a[22], a[23] = fn_prev, fn, total, float(r_weight)
        e = a[13] - a[12]
        old_term = fn_prev > 0.0 and np.isfinite(a[14]) and np.isfinite(a[15])
        a[24] = 0.5 * (fn_prev * (a[15] - a[14]) + fn * e) if old_term else 0.5 * (fn * e)
        if point.normal0 is not None:
            a[29:32] = [float(x) for x in point.normal0]
        rec["admit"].append(tuple(a))
    rec["pair"].append(
        (
            float(step),
            float(point.node),
            float(pss),
            float(point.face),
            *vertex_slots(point.vertices),
            float(point.raw_penetration),
            float(point.penetration),
            fn,
            total,
            float(point.normal_stiffness if area_report is None else area_report),
            float(kernels.norm3(law.friction)),
        )
    )


# Direction, current and previous identifiers, residual [J], diagnostics.
ResidueRow = tuple[str, int, int, int, float, *tuple[float | None, ...]]


def residue_row(
    point: "PreparedContactPoint",
    law: "ContactLawPoint",
    previous_map: dict[int, npt.NDArray[np.float64]],
    previous_force: float,
    normal_map: dict[int, npt.NDArray[np.float64]],
    work_residual: float,
    increment: npt.NDArray[np.float64],
    kernels: "ContactKernels",
    *,
    reverse: bool,
    endpoint_work: Callable[..., Any] | None = None,
    eroded: npt.NDArray[np.bool_] | None = None,
    neighbors: list[set[int]] | None = None,
) -> ResidueRow:
    """Return the normal-work debug row; forward search adds operands."""
    if not reverse:
        old_distance2 = (
            point.observation.signed_gap**2 if point.observation is not None else float("nan")
        )
    drive = (
        point.history.current_displacement
        if point.history is not None and point.history.old_weights is not None
        else point.displacement
    )
    if drive is None:
        raise ValueError("weighted friction record requires its current displacement")
    row: ResidueRow = (
        ("rev" if reverse else "fwd"),
        int(point.node),
        int(point.face),
        int(point.previous_tracker),
        float(work_residual),
        (
            -0.5 * kernels.nodal_work(previous_map, increment)
            if endpoint_work is None
            else endpoint_work(previous_map, None)
        ),
        (
            -0.5 * kernels.nodal_work(normal_map, increment)
            if endpoint_work is None
            else endpoint_work(normal_map, None)
        ),
        0.5 * (previous_force + law.spring) * (point.penetration - point.old_gap),
        previous_force,
        float(law.spring),
        float(point.old_gap),
        float(point.penetration),
        float(kernels.norm3(drive)),
        float(-np.dot(point.normal, drive)),
        1.0,
        bool(point.new),
        len(previous_map),
    )
    if not reverse:
        old = int(point.previous_tracker)
        row += (
            float("nan"),
            float(point.dip),
            float(np.sqrt(old_distance2)) if np.isfinite(old_distance2) else float("nan"),
            float(np.sqrt(point.distance2)),
            bool(eroded[old]) if eroded is not None and 0 <= old < len(eroded) else None,
            (int(point.face) in neighbors[old])
            if neighbors is not None and 0 <= old < len(neighbors)
            else None,
            bool(point.reset_debug),
        )
    return row


class ContactRecord:
    """The rank's sink of the per-birth record (one per run and rank)."""

    def __init__(self, directory: str, rank: int) -> None:
        self.path = os.path.join(directory, f"contact_record_rank{int(rank)}.npz")
        self.rows: dict[str, list[Any]] = {
            k: []
            for k in (
                "admit",
                "release",
                "flip",
                "count",
                "lifecycle",
                "deletion",
                "select",
                "lane",
                "motion",
                "fselect",
                "fcensus",
                "frelease",
            )
        }
        # the forward witness: per-class quotas and overflow, the outcome
        # join of each kept fselect row
        self.fw_quota, self.fw_overflow = dict(FSELECT_QUOTA), {name: 0 for name in FSELECT_QUOTA}
        self.fw_dropped = {name: 0 for name in FSELECT_QUOTA}
        self.fselect_join: list[npt.NDArray[np.float64]] = []
        self.fselect_kept_by: list[
            npt.NDArray[np.float64]
        ] = []  # per kept row: 0 its quota, 1 the capture alone
        self.fw_captured = 0  # the captured rows consumed
        self.fw_first_overflow = {
            name: -1 for name in FSELECT_QUOTA
        }  # the step of each class's first overflow
        # (selection witness) per event row: the node's previous selection
        # (face, distance, step) and the record's outcome of (step, node,
        # pass): admitted 1 / rejected reason + 10 / none -1; caps'
        # overflow
        self.select_join: list[npt.NDArray[np.float64]]
        self.select_join, self.witness_counts = (
            [],
            {"select": 0, "lane": 0, "select_overflow": 0, "lane_overflow": 0},
        )
        # node -> (face, distance, step) of its last returned reverse
        # selection
        self.last_selection: dict[int, tuple[int, float, float]] = {}
        # Snapshots: per-trigger quotas, master IDs and last consumed
        # master coordinates.
        self.snapshot_quota = dict(SNAPSHOT_QUOTA)
        self.snapshot_overflow = {k: 0 for k in SNAPSHOT_QUOTA}
        self.snapshots_written = 0
        self._master: npt.NDArray[np.int64] | None
        self._master_x: tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]] | None
        self._master, self._master_x = None, None
        # per release row its cause (the node's rejection row of the
        # release step, reason -1 when none: not a candidate with a face
        # nor 'nocand'); per admit / release row the reference unit normal
        # of its face (NaN when unknown)
        self.admit_normal: list[npt.NDArray[np.float64]]
        self.release_cause: list[npt.NDArray[np.float64]]
        self.release_normal: list[npt.NDArray[np.float64]]
        self.release_cause, self.admit_normal, self.release_normal = [], [], []
        self.snapshot_runs: list[npt.NDArray[np.float64]]
        self.snapshots: list[npt.NDArray[np.float64]]
        self.snapshots, self.snapshot_runs = [], []
        self.eroded: set[int] = set()
        self.slot_of = np.full(0, -1, dtype=np.int64)
        self.ids = np.zeros(0, dtype=np.int64)
        self.reference = np.zeros((0, 3))
        self.ring = np.zeros((0, RING, len(RING_COLUMNS)))
        self.ptr = np.zeros(0, dtype=np.int64)
        self.run = np.zeros((0, 3))  # start step, |x - x_c| at the start, last step
        self.run_key = np.zeros(
            (0, 6)
        )  # reason, 4 vertex ids, inside (the face's identity: its vertex ids)
        self.acc = np.zeros((0, len(NODE_FIELDS)))
        self.hist = np.zeros((0, HIST_BINS))
        self.cells: dict[
            tuple[int, ...], list[float]
        ] = {}  # sorted global vertex ids -> [t_first_admitted, t_first_enforced, F dt, n]
        self.steps, self.retried, self.last_step, self.consumed = 0, 0, -1, 0
        # terminal evaluations consumed (ContactRuntime.complete_endpoint;
        # booked as run_status books them)
        self.terminal = 0
        # These accepted evaluations have no force duration. Their consumed
        # ordinals distinguish them from retries at the same endpoint
        # index.
        self.topology_phases: list[tuple[float, ...]] = []

    # --- node slots ------------------------------------------------------
    def _slots(
        self, nodes: npt.ArrayLike, reference: npt.ArrayLike | None = None
    ) -> npt.NDArray[np.int64]:
        nodes = np.asarray(nodes, dtype=np.int64)
        if nodes.size == 0:
            return np.zeros(0, dtype=np.int64)
        top = int(nodes.max()) + 1
        if top > self.slot_of.size:
            grown = np.full(max(top, 2 * self.slot_of.size), -1, dtype=np.int64)
            grown[: self.slot_of.size] = self.slot_of
            self.slot_of = grown
        new = np.unique(nodes[self.slot_of[nodes] < 0])
        if new.size:
            first = self.ids.size
            self.slot_of[new] = first + np.arange(new.size)
            n = first + new.size
            self.ids = np.concatenate((self.ids, new))
            self.reference = np.concatenate((self.reference, np.full((new.size, 3), np.nan)))
            self.ring = np.concatenate((self.ring, np.zeros((new.size, RING, len(RING_COLUMNS)))))
            self.ptr = np.concatenate((self.ptr, np.zeros(new.size, dtype=np.int64)))
            self.run = np.concatenate((self.run, np.full((new.size, 3), -1.0)))
            self.run_key = np.concatenate((self.run_key, np.full((new.size, 6), np.nan)))
            acc = np.zeros((new.size, len(NODE_FIELDS)))
            acc[:, NODE_FIELDS.index("t_first_enforced")] = np.inf
            acc[:, NODE_FIELDS.index("t_last_enforced")] = -np.inf
            acc[:, NODE_FIELDS.index("pass")] = -1
            self.acc = np.concatenate((self.acc, acc))
            self.hist = np.concatenate((self.hist, np.zeros((new.size, HIST_BINS))))
            assert self.ids.size == n
        slots: npt.NDArray[np.int64] = self.slot_of[nodes]
        if reference is not None:
            missing = ~np.isfinite(self.reference[slots, 0])
            if np.any(missing):
                self.reference[slots[missing]] = np.asarray(reference, dtype=float)[missing]
        return slots

    # --- the producers' rows ---------------------------------------------
    @staticmethod
    def translate(
        record: dict[str, npt.NDArray[np.float64]],
        nodes: npt.ArrayLike | None = None,
        faces: npt.ArrayLike | None = None,
    ) -> dict[str, npt.NDArray[np.float64]]:
        """Return the evaluation's rows in the run's global numbering."""
        out = {}
        for kind, rows in record.items():
            rows = np.array(rows, dtype=float, copy=True)
            if rows.ndim == 2:
                check_width(kind, rows)  # a producer of another layout fails loudly
            rows = rows.reshape(-1, WIDTH[kind])
            if nodes is not None and len(rows):
                lut = np.asarray(nodes, dtype=float)
                for c in tuple(NODE_COLUMNS.get(kind, ())) + tuple(VERTEX_COLUMNS.get(kind, ())):
                    ok = rows[:, c] >= 0
                    rows[ok, c] = lut[rows[ok, c].astype(np.int64)]
            if faces is not None and len(rows):
                lut = np.asarray(faces, dtype=float)
                for c in FACE_COLUMNS.get(kind, ()):
                    ok = rows[:, c] >= 0
                    rows[ok, c] = lut[rows[ok, c].astype(np.int64)]
            out[kind] = rows
        return out

    def consume(
        self,
        step: int,
        time: float,
        dt: float,
        record: dict[str, npt.NDArray[np.float64]],
        *,
        reference: Callable[..., Any] | None = None,
        cell_keys: Sequence[tuple[int, ...] | None] | None = None,
        terminal: bool = False,
        phase: str | None = None,
    ) -> None:
        """One accepted evaluation's rows (global numbering).

        `reference(nodes)` gives the nodes' reference coordinates;
        `cell_keys` the plate owner cell key of each pair row (None
        entries: unknown). Topology motion/event rows are explicit
        zero-duration observations; the cached next live force contributes
        its actual duration separately.
        """
        if phase is not None and phase not in TOPOLOGY_PHASES:
            raise ValueError("unknown contact record phase")
        if phase is not None and (terminal or dt != 0.0):
            raise ValueError(
                "contact topology records require zero duration and a nonterminal phase"
            )
        cell_keys = None if cell_keys is None else tuple(cell_keys)
        step = int(step)
        if phase is not None:
            self.topology_phases.append(
                (self.consumed + 1, step, float(time), TOPOLOGY_PHASES.index(phase))
            )
        elif terminal:
            self.terminal += 1  # the terminal evaluation at the last step's index (not a retry)
        elif step <= self.last_step:
            self.retried += (
                1  # a step booked twice (a retried step): its rows are appended again, counted
            )
        if phase is None:
            self.last_step = step
        self.consumed += 1
        reject = record["reject"]
        if len(reject):
            eroded = reject[:, 3] == 7
            if np.any(eroded):  # 'eroded' once per node, at its first eroded step
                keep = np.ones(len(reject), dtype=bool)
                for k in np.flatnonzero(eroded):
                    n = int(reject[k, 1])
                    keep[k] = n not in self.eroded
                    self.eroded.add(n)
                reject = reject[keep]
        if len(reject):
            nodes = reject[:, 1].astype(np.int64)
            nodes, first = np.unique(nodes, return_index=True)
            reject = reject[first]
            slots = self._slots(nodes)
            entry = reject[:, RING_COLUMNS]
            self.ring[slots, self.ptr[slots] % RING] = entry
            self.ptr[slots] += 1
            run_keys = np.column_stack((reject[:, 3], reject[:, 5:9], reject[:, 12]))
            same = (self.run[slots, 2] == step - 1) & np.all(
                (self.run_key[slots] == run_keys)
                | (np.isnan(self.run_key[slots]) & np.isnan(run_keys)),
                axis=1,
            )
            fresh = slots[~same]
            self.run[fresh, 0] = step
            self.run[fresh, 1] = reject[~same, 9]
            self.run[slots, 2] = step
            self.run_key[slots] = run_keys
        self._consume_witness(step, record)
        admit = record["admit"]
        release = record["release"]
        if len(release):
            slots = self._slots(release[:, 1].astype(np.int64))
            last = self.ring[slots, (self.ptr[slots] - 1) % RING]
            same = (self.ptr[slots] > 0) & (last[:, 0] == step)
            cause = np.full((len(release), 9), np.nan)
            cause[:, 0], cause[:, 1] = release[:, 0], release[:, 1]
            cause[:, 2] = np.where(same, last[:, 1], -1.0)
            cause[same, 3:7] = last[same, 3:7]
            cause[same, 7], cause[same, 8] = last[same, 7], last[same, 10]
            self.release_cause.append(cause)
            self.release_normal.append(self._normals(release[:, 4:8], reference))
        if len(admit):
            self.admit_normal.append(self._normals(admit[:, 7:11], reference))
        for kind in ("admit", "release", "flip", "count", "fcensus", "frelease"):
            if kind in record and len(record[kind]):
                self.rows[kind].append(np.asarray(record[kind], dtype=float))
        self._consume_forward(record)
        if len(admit):
            loaded = admit[admit[:, 19] > 0.0]  # g0 > 0: the law's branch point (s < p)
            if len(loaded):
                slots = self._slots(loaded[:, 1].astype(np.int64))
                order = (self.ptr[slots, None] - RING + np.arange(RING)[None, :]) % RING
                rings = self.ring[slots[:, None], order]
                valid = (
                    np.arange(RING)[None, :] >= RING - np.minimum(self.ptr[slots], RING)[:, None]
                )
                rings[~valid] = np.nan
                self.snapshots.append(
                    np.concatenate((loaded[:, :2], rings.reshape(len(loaded), -1)), axis=1)
                )
                self.snapshot_runs.append(np.column_stack((loaded[:, :2], self.run[slots])))
        pair = record["pair"]
        if len(pair):
            slots = self._slots(
                pair[:, 1].astype(np.int64),
                None if reference is None else reference(pair[:, 1].astype(np.int64)),
            )
            fn, total, area = pair[:, 10], pair[:, 11], pair[:, 12]
            enforced, inert = fn > 0.0, pair[:, 9] == 0.0
            a, f = self.acc, NODE_FIELDS.index
            np.add.at(a[:, f("admitted_n")], slots, 1.0)
            np.add.at(a[:, f("enforced_n")], slots, enforced.astype(float))
            np.add.at(a[:, f("inert_n")], slots, inert.astype(float))
            np.add.at(a[:, f("clipped_n")], slots, (enforced & (total == 0.0)).astype(float))
            a[slots, f("pass")] = pair[:, 2]
            e = np.flatnonzero(enforced & (area > 0.0))
            if e.size:
                traction = total[e] / area[e]
                np.maximum.at(a[:, f("traction_max")], slots[e], traction)
                np.minimum.at(a[:, f("t_first_enforced")], slots[e], float(time))
                np.maximum.at(a[:, f("t_last_enforced")], slots[e], float(time))
            if cell_keys is not None:
                for k, key in enumerate(cell_keys):
                    if key is None:
                        continue
                    c = self.cells.get(key)
                    if c is None:
                        c = self.cells[key] = [float(time), np.inf, 0.0, 0, -1, int(pair[k, 1])]
                    if enforced[k]:
                        if c[4] < 0:
                            c[4] = int(pair[k, 1])  # the first enforced node
                        c[1] = min(c[1], float(time))
                        c[3] += 1
            self.accumulate_endpoint_force(dt, pair, cell_keys=cell_keys)
        self.steps += 1
        if self.consumed % WRITE_EVERY == 0:
            self.write()

    def accumulate_endpoint_force(
        self,
        dt: float,
        pair: npt.ArrayLike,
        *,
        cell_keys: Sequence[tuple[int, ...] | None] | None = None,
    ) -> None:
        """Weight recorded endpoint forces without repeating event rows.

        This reporting-only operation changes force-duration sums and their
        traction histogram. Admissions, enforcement counts, times,
        witnesses and consumed/retry counters belong to consume, never to
        cache reuse.
        """
        dt = float(dt)
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError("contact force duration must be finite and nonnegative")
        pair = np.asarray(pair, dtype=float)
        check_width("pair", pair)
        keys = None if cell_keys is None else tuple(cell_keys)
        if keys is not None and len(keys) != len(pair):
            raise ValueError("contact endpoint cell keys and pair rows differ")
        if not len(pair) or dt == 0.0:
            return
        nodes = pair[:, 1].astype(np.int64)
        if (
            np.any(nodes < 0)
            or np.any(nodes >= self.slot_of.size)
            or np.any(self.slot_of[nodes] < 0)
        ):
            raise ValueError("contact endpoint force has not been recorded")
        if keys is not None and any(key is not None and key not in self.cells for key in keys):
            raise ValueError("contact endpoint owner cell has not been recorded")
        slots = self.slot_of[nodes]
        fn, total, area = pair[:, 10], pair[:, 11], pair[:, 12]
        enforced = fn > 0.0
        f = NODE_FIELDS.index
        np.add.at(self.acc[:, f("impulse_n")], slots, np.where(enforced, total * dt, 0.0))
        np.add.at(self.acc[:, f("impulse_t")], slots, pair[:, 13] * dt)
        e = np.flatnonzero(enforced & (area > 0.0))
        if e.size:
            traction = total[e] / area[e]
            with np.errstate(divide="ignore"):
                b = np.floor(
                    (np.log10(np.maximum(traction, 1e-300)) - HIST_LO)
                    / (HIST_HI - HIST_LO)
                    * HIST_BINS
                )
            b = np.clip(b, 0, HIST_BINS - 1).astype(np.int64)
            np.add.at(self.hist, (slots[e], b), total[e] * dt)
        if keys is not None:
            for k, key in enumerate(keys):
                if key is not None and enforced[k]:
                    self.cells[key][2] += float(total[k]) * dt

    def _consume_forward(self, record: dict[str, npt.NDArray[np.float64]]) -> None:
        """Consume fselect rows under per-class quotas, with outcomes."""
        fsel = np.asarray(record.get("fselect", ()), dtype=float).reshape(-1, WIDTH["fselect"])
        if not len(fsel):
            return
        outcome = {}
        for row in np.asarray(record.get("pair", ()), dtype=float).reshape(-1, WIDTH["pair"]):
            if row[2] == 0.0:
                outcome[int(row[1])] = 1.0
        for row in np.asarray(record.get("reject", ()), dtype=float).reshape(-1, WIDTH["reject"]):
            if row[2] == 0.0 and int(row[1]) not in outcome:
                outcome[int(row[1])] = 10.0 + row[3]
        keep, kept_by = [], []
        for k, row in enumerate(fsel):
            bits = int(row[3])
            classes = [name for name, b in FSELECT_CLASSES if bits & b]
            kept = any(self.fw_quota[c] > 0 for c in classes)
            for c in classes:
                if self.fw_quota[c] > 0:
                    self.fw_quota[c] -= 1
                else:
                    self.fw_overflow[c] += 1
                    if self.fw_first_overflow[c] < 0:
                        self.fw_first_overflow[c] = int(row[0])
            captured = bool(bits & FW_CAPTURED)
            self.fw_captured += int(captured)
            if not kept:
                for c in classes:
                    self.fw_dropped[c] += 1
            if kept or captured:  # the capture rescues a row, it never charges or frees a quota
                keep.append(k)
                kept_by.append(0.0 if kept else 1.0)
        if keep:
            self.rows["fselect"].append(fsel[keep])
            self.fselect_join.append(
                np.asarray([outcome.get(int(fsel[k, 1]), -1.0) for k in keep], dtype=float)
            )
            self.fselect_kept_by.append(np.asarray(kept_by, dtype=float))

    def _consume_witness(self, step: int, record: dict[str, npt.NDArray[np.float64]]) -> None:
        """Consume the selection witness's event, lane and motion rows."""
        select = record.get("select")
        if select is None:
            return
        select, lane = np.asarray(select, dtype=float), np.asarray(record["lane"], dtype=float)
        if len(select):
            outcome = {}
            for row in np.asarray(record["pair"], dtype=float):
                if row[2] == 1.0:
                    outcome[int(row[1])] = 1.0
            for row in np.asarray(record["reject"], dtype=float):
                if row[2] == 1.0 and int(row[1]) not in outcome:
                    outcome[int(row[1])] = 10.0 + row[3]
            join = np.full((len(select), 4), np.nan)
            for k, row in enumerate(select):
                node = int(row[1])
                last = self.last_selection.get(node)
                if last is not None:
                    join[k, :3] = last
                join[k, 3] = outcome.get(node, -1.0)
            self._append_witness("select", select, join=join)
        if len(lane):
            self._append_witness("lane", lane)
        motion = np.asarray(record.get("motion", ()), dtype=float).reshape(-1, WIDTH["motion"])
        if len(motion):
            self.rows["motion"].append(motion)
        for node, face, d2 in np.asarray(record.get("sel", ()), dtype=float).reshape(
            -1, WIDTH["sel"]
        ):
            self.last_selection[int(node)] = (face, float(np.sqrt(d2)), float(step))

    def _append_witness(
        self,
        kind: str,
        rows: npt.NDArray[np.float64],
        *,
        join: npt.NDArray[np.float64] | None = None,
    ) -> None:
        """Apply one record cap to rows and their selection join."""
        room = max(WITNESS_CAPS[kind] - self.witness_counts[kind], 0)
        self.witness_counts[kind + "_overflow"] += max(len(rows) - room, 0)
        if room:
            self.rows[kind].append(rows[:room])
            if join is not None:
                self.select_join.append(join[:room])
            self.witness_counts[kind] += min(room, len(rows))

    def master_ids(self, topo: "ContactTopology") -> npt.NDArray[np.int64]:
        """Return the master body's vertex ids, fixed for the run."""
        if self._master is None:
            cells = getattr(topo, "reverse_cells", None)
            if cells is not None:
                v = np.asarray(cells[1], dtype=np.int64)
                ids = np.unique(v[v >= 0])
            else:
                ids = np.unique(
                    np.concatenate(
                        [np.asarray(f, dtype=np.int64) for f in topo.bullet_master_el_verts]
                    )
                )
            self._master = ids
        return self._master

    def triggers(self, staged: dict[str, npt.NDArray[np.float64]], step: int) -> dict[str, Any]:
        """Return the step's snapshot triggers with quota left, or None."""
        select = np.asarray(staged.get("select", ()), dtype=float).reshape(-1, WIDTH["select"])
        reject = np.asarray(staged.get("reject", ()), dtype=float).reshape(-1, WIDTH["reject"])
        admit = np.asarray(staged.get("admit", ()), dtype=float).reshape(-1, WIDTH["admit"])
        motion = np.asarray(staged.get("motion", ()), dtype=float).reshape(-1, WIDTH["motion"])
        bits = select[:, 3].astype(np.int64) if len(select) else np.zeros(0, np.int64)
        found = {
            "inside_filter_keep": bool(np.any((select[:, 56] == 1.0) & ((bits & 3) != 0)))
            if len(select)
            else False,
            "blocked": bool(np.any((bits & 16) != 0)),
            "deep_inside": bool(
                np.any((reject[:, 2] == 1.0) & (reject[:, 3] == 2.0) & (reject[:, 12] == 1.0))
            ),
            "offset_birth": bool(np.any((admit[:, 2] == 1.0) & (admit[:, 19] > 0.0))),
            "dead_or_floor": bool(np.any((motion[:, 4] > 0.0) | (motion[:, 5] > 0.0))),
        }
        taken = [k for k, hit in found.items() if hit and self.snapshot_quota[k] > 0]
        payload = dict(
            step=float(step),
            found=np.asarray([found[k] for k in SNAPSHOT_QUOTA], dtype=bool),
            classes=np.asarray([k in taken for k in SNAPSHOT_QUOTA], dtype=bool),
        )
        if taken:
            payload.update(
                {
                    kind: np.asarray(staged.get(kind, ()), dtype=float).reshape(-1, WIDTH[kind])
                    for kind in (
                        "select",
                        "lane",
                        "motion",
                        "active",
                        "admit",
                        "reject",
                        "pair",
                        "flip",
                        "query",
                        "sel",
                    )
                }
            )
        return payload

    def witness_coordinates(
        self,
        step: int,
        time: float,
        master: npt.NDArray[np.int64],
        x: npt.NDArray[np.float64],
        payload: dict[str, Any],
    ) -> None:
        """Hold the consumed master coordinates and write any snapshot."""
        if payload is not None:  # quotas and overflow booked here, at consumption (transactional)
            for k, hit, taken in zip(SNAPSHOT_QUOTA, payload["found"], payload["classes"]):
                if taken:
                    self.snapshot_quota[k] -= 1
                elif hit:
                    self.snapshot_overflow[k] += 1
        if payload is not None and np.any(payload["classes"]):
            held = self._master_x
            previous = (
                held[1]
                if (held is not None and np.array_equal(held[0], master))
                else np.full_like(x, np.nan)
            )
            payload.update(
                time=float(time),
                consumed=float(self.consumed),
                master_ids=np.asarray(master),
                master_x=x,
                master_x_prev=previous,
            )
            # the consumption ordinal makes the name unique (a terminal
            # evaluation or a retried step reuses a step)
            name = os.path.join(
                os.path.dirname(self.path),
                f"selection_snapshot_{int(step):07d}_{int(self.consumed):07d}_rank"
                f"{self.path.rsplit('rank', 1)[1].split('.')[0]}.npz",
            )
            tmp = name + ".tmp.npz"
            np.savez_compressed(tmp, **payload)
            os.replace(tmp, name)
            self.snapshots_written += 1
        self._master_x = (
            np.array(master, copy=True),
            np.array(x, copy=True),
        )  # ids and coordinates, held

    @staticmethod
    def _normals(
        vertices: npt.NDArray[np.float64], reference: Callable[..., Any] | None
    ) -> npt.NDArray[np.float64]:
        """Return unit Newell normals of faces in reference coordinates."""
        out = np.full((len(vertices), 3), np.nan)
        if reference is None:
            return out
        for k, row in enumerate(np.asarray(vertices, dtype=np.int64)):
            ids = row[row >= 0]
            if len(ids) < 3:
                continue
            x = np.asarray(reference(ids), dtype=float).reshape(-1, 3)
            if not np.all(np.isfinite(x)):
                continue
            n = np.zeros(3)
            for i in range(len(x)):
                a, b = x[i], x[(i + 1) % len(x)]
                n += [
                    (a[1] - b[1]) * (a[2] + b[2]),
                    (a[2] - b[2]) * (a[0] + b[0]),
                    (a[0] - b[0]) * (a[1] + b[1]),
                ]
            # Reporting must not depend on the selected BLAS kernel's
            # reduction.
            length = math.hypot(float(n[0]), float(n[1]), float(n[2]))
            if length > 0.0:
                out[k] = n / length
        return out

    def lifecycle(self, rows: list[tuple[float, ...]]) -> None:
        """Lifecycle rows of a surface rebuild (global numbering)."""
        if len(rows):
            self.rows["lifecycle"].append(
                np.asarray(rows, dtype=float).reshape(-1, WIDTH["lifecycle"])
            )

    def deletions(
        self, time: float, step: int, keys: list[tuple[int, ...]], causes: npt.NDArray[np.int64]
    ) -> None:
        """Record deleted plate cells: sorted global vertex ids, cause."""
        for key, cause in zip(keys, causes):
            ids = list(key)[:8] + [-1] * (8 - min(len(key), 8))
            self.rows["deletion"].append(
                np.asarray(
                    [[float(time), float(step), float(len(key)), float(cause), *ids]], dtype=float
                )
            )

    # --- output ----------------------------------------------------------
    def arrays(self) -> dict[str, npt.NDArray[np.generic]]:
        out = {
            k: (np.concatenate(v) if v else np.zeros((0, WIDTH[k]))) for k, v in self.rows.items()
        }
        out["snapshot"] = (
            np.concatenate(self.snapshots)
            if self.snapshots
            else np.zeros((0, 2 + RING * len(RING_COLUMNS)))
        )
        out["snapshot_run"] = (
            np.concatenate(self.snapshot_runs) if self.snapshot_runs else np.zeros((0, 5))
        )
        out["release_cause"] = (
            np.concatenate(self.release_cause) if self.release_cause else np.zeros((0, 9))
        )
        out["admit_normal"] = (
            np.concatenate(self.admit_normal) if self.admit_normal else np.zeros((0, 3))
        )
        out["release_normal"] = (
            np.concatenate(self.release_normal) if self.release_normal else np.zeros((0, 3))
        )
        out["node_ids"], out["node_reference"] = self.ids, self.reference
        out["node_acc"], out["node_traction_hist"] = self.acc, self.hist
        keys = sorted(self.cells)
        out["cell_keys"] = np.asarray(
            [list(k)[:8] + [-1] * (8 - min(len(k), 8)) for k in keys], dtype=np.int64
        ).reshape(-1, 8)
        out["cell_acc"] = np.asarray(
            [self.cells[k][:3] + [float(x) for x in self.cells[k][3:]] for k in keys], dtype=float
        ).reshape(-1, 6)  # first admitted, first enforced, F dt, n, nodes
        out["meta"] = np.asarray(
            [self.steps, self.retried, RING, HIST_LO, HIST_HI, HIST_BINS, self.terminal],
            dtype=float,
        )
        out["topology_phases"] = np.asarray(self.topology_phases, dtype=float).reshape(-1, 4)
        out["topology_phase_names"] = np.asarray(TOPOLOGY_PHASES)
        out["topology_phase_counts"] = np.asarray(
            [sum(row[3] == k for row in self.topology_phases) for k in range(len(TOPOLOGY_PHASES))],
            dtype=np.int64,
        )
        out["select_join"] = (
            np.concatenate(self.select_join) if self.select_join else np.zeros((0, 4))
        )
        out["schema"] = np.asarray([2], dtype=np.int64)
        out["fselect_join"] = (
            np.concatenate(self.fselect_join) if self.fselect_join else np.zeros(0)
        )
        out["fw_quota"] = np.asarray(
            [
                [FSELECT_QUOTA[n] - self.fw_quota[n], self.fw_overflow[n], self.fw_dropped[n]]
                for n, _ in FSELECT_CLASSES
            ],
            dtype=float,
        )  # kept, overflow, dropped per class
        out["fselect_kept_by"] = (
            np.concatenate(self.fselect_kept_by) if self.fselect_kept_by else np.zeros(0)
        )
        out["fw_capture"] = np.asarray(
            [self.fw_captured] + [self.fw_first_overflow[n] for n, _ in FSELECT_CLASSES],
            dtype=float,
        )  # captured rows consumed, each class's first overflow step
        out["witness_counts"] = np.asarray(
            [self.witness_counts[k] for k in ("select", "lane", "select_overflow", "lane_overflow")]
            + [self.snapshots_written]
            + [self.snapshot_overflow[k] for k in SNAPSHOT_QUOTA],
            dtype=float,
        )
        return out

    def forward_witness(self) -> dict[str, Any]:
        """Return the forward-witness census for library callers."""
        cen = (
            np.concatenate(self.rows["fcensus"])
            if self.rows["fcensus"]
            else np.zeros((0, WIDTH["fcensus"]))
        )
        rel = (
            np.concatenate(self.rows["release"])
            if self.rows["release"]
            else np.zeros((0, WIDTH["release"]))
        )
        fre = (
            np.concatenate(self.rows["frelease"])
            if self.rows["frelease"]
            else np.zeros((0, WIDTH["frelease"]))
        )
        return forward_summary(
            cen,
            rel,
            fre,
            self.fw_quota,
            self.fw_overflow,
            self.fw_dropped,
            captured=self.fw_captured,
            first_overflow=self.fw_first_overflow,
        )

    def write(self) -> None:
        """Rewrite atomically (tmp + rename): never a truncated file."""
        tmp = self.path + ".tmp.npz"
        np.savez(tmp, allow_pickle=False, **self.arrays())
        os.replace(tmp, self.path)


def check_width(kind: str, rows: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Check that 2-D record rows have the kind's width; never reshape."""
    a = np.asarray(rows)
    if (
        a.ndim != 2
        or (a.shape[0] and a.shape[1] != WIDTH[kind])
        or (not a.shape[0] and a.shape[1] not in (0, WIDTH[kind]))
    ):
        raise ValueError(
            f"record kind {kind!r}: rows of width {a.shape[1] if a.ndim == 2 else a.shape} where "
            f"{WIDTH[kind]} is the layout"
        )
    return a


def forward_summary(
    census: npt.NDArray[np.float64],
    release: npt.NDArray[np.float64],
    frelease: npt.NDArray[np.float64],
    quota: dict[str, int],
    overflow: dict[str, int],
    dropped: dict[str, int] | None = None,
    *,
    captured: int = 0,
    first_overflow: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return census totals, identity mismatches and frelease identity."""
    census = np.asarray(census, dtype=float).reshape(-1, WIDTH["fcensus"])
    c = {name: k for k, name in enumerate(FCENSUS_COLUMNS)}
    totals = {name: int(census[:, c[name]].sum()) for name in FCENSUS_COLUMNS[2:]}
    resets = int(
        (census[:, c["far_fail"]] + census[:, c["elig_fail"]] != census[:, c["track_reset"]]).sum()
    )
    fallback = int((census[:, c["fallback"]] != census[:, c["global_path"]]).sum())
    release = np.asarray(release, dtype=float).reshape(-1, WIDTH["release"])
    frelease = np.asarray(frelease, dtype=float).reshape(-1, WIDTH["frelease"])
    rel_keys = Counter((int(r[0]), int(r[1])) for r in release if r[2] == 0.0)
    fre_keys = Counter((int(r[0]), int(r[1])) for r in frelease)
    return {
        "source": "record",
        "census_rows": len(census),
        "totals": totals,
        "identity_mismatches": {"resets": resets, "fallback": fallback},
        "frelease_rows": len(frelease),
        "release_pass0_rows": int(sum(rel_keys.values())),
        "frelease_key_mismatches": int(
            sum(((rel_keys - fre_keys) + (fre_keys - rel_keys)).values())
        ),
        "kept": {n: FSELECT_QUOTA[n] - int(quota[n]) for n, _ in FSELECT_CLASSES},
        "overflow": {n: int(overflow[n]) for n, _ in FSELECT_CLASSES},
        "dropped": {n: int((dropped or {}).get(n, 0)) for n, _ in FSELECT_CLASSES},
        # the captured rows (outside the quotas) and each class's first
        # overflow step (-1: none)
        "captured": int(captured),
        "first_overflow_step": {
            n: int((first_overflow or {}).get(n, -1)) for n, _ in FSELECT_CLASSES
        },
    }
