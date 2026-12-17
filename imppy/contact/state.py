"""Contact histories and per-call accounting.

ContactStepAccum is created for each solve and drained into that call's
diagnostics. ContactState persists across steps: engagement, slip custody,
onset observations, search warm starts and cumulative search diagnostics.

One state serves the selected contact role, keyed by node ID. The slave
populations are disjoint, as checked by contact.role. Helpers below
implement admission, continuation, closure and energy bookkeeping.
"""

import copy
import math
from collections.abc import Callable, Iterator, Mapping, MutableMapping
from dataclasses import dataclass, field, fields
from types import ModuleType
from typing import TYPE_CHECKING, Any, NoReturn, TypeVar

import numpy as np
import numpy.typing as npt

from imppy.contact.accounting import _evidence_max
from imppy.contact.endpoint_work import accurate_endpoint_work
from imppy.contact.geometry import _norm3_fresh, material_residual, triangle_material_point
from imppy.contact.work import (
    ENGAGEMENT_FIELDS,
    engage_state_new,
    nodal_force_work,
    scaled_force_map,
)

if TYPE_CHECKING:
    from collections.abc import ItemsView, Iterable, Sequence, ValuesView
    from typing import Protocol, SupportsIndex, overload

    _Leaf = npt.NDArray[Any] | None
    _Vertices = Sequence[int | np.int64] | npt.NDArray[np.int64]
    _NodeIndex = dict[int, dict[tuple[int, int], None]]
    _ID = int | np.integer[Any]
    _Remap = Mapping[int, _ID]
    _T = TypeVar("_T")
    from imppy.contact.kernels import ContactKernels

    class _NativeHistory(Protocol):
        """Python interface to NativeHistoryStore."""

        @property
        def generation(self) -> int: ...
        @property
        def has_tracker(self) -> bool: ...
        def clone(self) -> "_NativeHistory": ...
        def channel(self, name: str, /) -> dict[Any, Any] | _Leaf: ...
        def keys(self, name: str, /) -> list[Any]: ...
        def size(self, name: str, /) -> int: ...
        def update_channels(self, channels: dict[str, object], /) -> None: ...
        def support(self) -> tuple[set[int], set[int]]: ...
        def damped_nodes(self) -> tuple[set[int], int]: ...
        def tracked(self, nodes: Iterable[int] | None = None) -> list[tuple[int, int]]: ...
        def remap(self, nodes: _Remap, faces: _Remap, count: int = -1, /) -> None: ...


_K = TypeVar("_K")


@dataclass(slots=True)
class ContactStepAccum:
    """PER-CALL contact accumulators. One instance per contact solve.

    NEVER module-level. A fresh object per solve is what keeps these
    correct: a field that exists is initialised, so there is no reset block
    to hold in sync and no forgotten line to leak a value across steps
    -- which fails silently, as a diagnostic that drifts rather than as an
    exception.


    One instance per call, booked by the ONE force-carrying direction the
    role selects (_FORWARD_PASS / _REVERSE_PASS are mutually exclusive, and
    the passive opposite-role search leaves its loop before any booking).
    The energy-transfer booking reads this single instance whichever
    direction is selected.
    """

    released_E: float = 0.0  # normal-channel residuals discarded [J] -> numerical_work
    released_Et: float = 0.0  # tangential-channel residuals [J]
    overlap_accepted: float = 0.0  # accepted depth this call [m]
    overlap_accepted_n: int = 0  # ... event count (int, not float)
    overlap_accepted_max: float = 0.0  # ... per-event max [m]
    # stiffness re-marking [J]: with the fixed reference measure, exactly
    # the cap's kink share (zero to roundoff with the cap off);
    # energy-transfer key used by the energy-transfer schema
    area_remark: float = 0.0
    weight_remark: float = 0.0  # (STATE) nodal-trapezoid work minus scalar gap work [J]
    # the crossing interval's trapezoid residue 1/2 fn g_prev (+ the
    # tangential one) [J] -> +numerical_work, gross ungated
    onset_weight: float = 0.0
    weight_remark_n: float = 0.0  # (SPLIT, net) normal-channel share of weight_remark [J]
    weight_remark_t: float = 0.0  # (SPLIT, net) tangential-channel share of weight_remark [J]
    # (ATTRIBUTION) the slipping step's scalar trapezoid minus (dE_t + dD):
    # the kinked-path quadrature residue inside weight_remark_t [J]
    slip_kink: float = 0.0
    # (ATTRIBUTION) 1/2 K (|s|^2 - |T s|^2): stick energy lost by the slip
    # transport's projection fallback [J]
    transport_loss: float = 0.0
    transport_fallback_n: int = 0  # (ATTRIBUTION) ... how often the fallback shortened the slip
    regrace_n: int = 0  # (counters) closed pairs whose node re-engaged within its grace window
    regrace_Et: float = 0.0  # (counters) the released_Et of those closures [J]
    sep_events: int = 0  # (GRACE) pairs closed this call (no force acted)
    sep_E: float = 0.0  # (GRACE) spring energy unloaded at those closures [J]
    weight_gross: float = 0.0  # (CHANNEL-GROSS) sum of |per-pair weight residues| [J]
    weight_gross_n: float = 0.0  # (SPLIT) ... normal channel share [J]
    weight_gross_t: float = 0.0  # (SPLIT) ... tangential channel share [J]
    area_gross: float = 0.0  # (CHANNEL-GROSS) sum of |per-pair re-marking terms| [J]
    # (CHANNEL-GROSS) sum of |per-pair onset residues| [J] (ungated:
    # tau/(1-tau) of the pair's energy at first touch)
    onset_gross: float = 0.0
    # (PASSIVE split) the normal share of onset_weight [J] (>= 0 under
    # contact.overlap_offset)
    onset_weight_n: float = 0.0
    # (PASSIVE split) the tangential share [J] (the crossing slip
    # / friction kinks of a birth: either sign)
    onset_weight_t: float = 0.0
    trunc_abs: float = 0.0  # sum of 1/2 |dF · du| over pair-steps [J], the trapezoid's bound
    deact_overlap_n: int = 0  # sweep releases still penetrating in the law (raw - g0 > 0)
    deact_overlap_passive_n: int = (
        0  # ... penetrating, but inside the offset the closure erases (0 < raw <= g0)
    )
    deact_unclassified_n: int = (
        0  # ... unclassifiable (no stored normal; no stored point, unloaded)
    )
    deact_transfer_loaded_n: int = (
        0  # ... transferred pairs (no stored point) still loaded (fn_prev > 0)
    )
    deact_deletion_n: int = (
        0  # sweep releases (lanes 1 / 4) whose master material the deletion removed (lane 5)
    )
    deletion_E: float = (
        0.0  # the stored energy deletion released [J] (sweep: lane 5's E_old + slip E; rebuild:
    )
    # the transfers' stick energy): numerical_work -> removed_contact
    deact_delayed_n: int = (
        0  # lane-1 releases with no not-excluded holder of x_{n-1} (not booked; REPORT)
    )
    deact_undecided_n: int = (
        0  # lane-1 releases not booked only because of undecided holders (REPORT)
    )
    # evaluated unbooked lane-1 releases with certified material (certified
    # live-material support)
    deact_firm_n: int = 0
    deact_unevaluated_n: int = (
        0  # eligible releases (lane 1 / marked lane 4) the context could not evaluate
    )
    deact_overlap_rev_n: int = (
        0  # the reverse pass's share of deact_overlap_n (the partition per pass)
    )
    deact_delayed_rev_n: int = 0  # ... of deact_delayed_n
    deact_undecided_rev_n: int = 0  # ... of deact_undecided_n
    deact_firm_rev_n: int = 0  # ... of deact_firm_n

    def book_tangential_release_work(self, work: float) -> None:
        """Book a discarded spring's endpoint work and truncation bound.

        The caller owns history removal and released/deleted stored energy.
        Keep the net, channel gross and trapezoid-bound additions in order.
        """
        self.weight_remark += work
        self.weight_remark_t += work
        self.weight_gross += abs(work)
        self.weight_gross_t += abs(work)
        self.trunc_abs += abs(work)

    def merge(self, values: dict[str, float]) -> None:
        """Merge completed local accounting, keeping per-event maxima."""
        for name, value in values.items():
            previous = getattr(self, name)
            setattr(
                self,
                name,
                _evidence_max(previous, value) if name in MAXIMUM_FIELDS else previous + value,
            )


# The accumulators reduced by MAX (a per-event maximum), every other one by
# SUM: merge(), the closure reductions (imppy/contact/distributed/solver.py
# and cpp/execution.hpp visit_contact_step_accum) and the native maxima
# map.
MAXIMUM_FIELDS = ("overlap_accepted_max",)


@dataclass(frozen=True, slots=True)
class ContactState:
    """The whole persistent contact state: what a step hands the next one.

    THIS IS THE SUBSTITUTABILITY CONTRACT. An alternative contact
    formulation must either accept and return this, or declare that it
    needs none of it -- a formulation that silently keeps its own history
    cannot be swapped in and out mid-study without changing the answer.

    FROZEN, but the contents are not: every field is a mapping, an array or
    a one-element cell mutated in place. The set of channels is fixed; what
    they hold evolves. Cell-valued fields (one-element lists) are the
    driver's idiom for state a function must be able to rebind through.

    Every field but `kin_planes` starts empty and the type says so; the
    driver constructs `ContactState(kin_planes=...)` and nothing else.
    kin_planes is a compatibility channel another subsystem writes (the
    rigid-bullet kinematic arrest layer publishes hull planes). Contact
    eligibility uses current live-body membership, never these
    preceding-pose planes. The driver keeps its cell and hands it in for
    existing capture/restore users.
    """

    kin_planes: list  # cell: last step's bullet hull planes (fn, fb)

    # --- the selected role's physical state ------------------------------
    engage: dict = field(default_factory=engage_state_new)
    slip_history: "PairHistoryMap" = field(default_factory=lambda: PairHistoryMap())
    slip_normal: "PairHistoryMap" = field(default_factory=lambda: PairHistoryMap())
    slip_frame: "PairHistoryMap" = field(default_factory=lambda: PairHistoryMap())
    slip_stored_E: "PairHistoryMap" = field(default_factory=lambda: PairHistoryMap())
    ft_nodal_prev: "PairHistoryMap" = field(default_factory=lambda: PairHistoryMap())
    normal_force_prev: "HistoryMap[int]" = field(default_factory=lambda: HistoryMap())
    gap_prev: "HistoryMap[int]" = field(default_factory=lambda: HistoryMap())

    # engage             what engage_state_new() returns: per slave node
    #                    the gap, face, state energy, fn_prev, last_active
    #                    (the step) and last_active_t (the physical time,
    #                    the grace window's), cap flag and pairing identity
    #                    (weights, vertices), g0 and the positive stiffness
    #                    Kn fixed per node/opposing-body episode
    # slip_history       (slave node, master face) -> accumulated
    #                    tangential slip
    # slip_normal        ... -> the normal the slip was measured against
    # slip_frame         ... -> (ordered material vertex IDs, orthonormal
    #                    frame rows)
    # slip_stored_E      ... -> tangential state energy 1/2 kt A |s_ret|^2
    #                    [J]
    # ft_nodal_prev      ... -> applied tangential force map at the last
    #                    active step
    # normal_force_prev  slave node -> applied normal force map at the last
    #                    active step
    # gap_prev           slave node -> OnsetObservation of the last
    #                    selected face

    # Sparse mapping contract for snapshots, migration and the Python
    # reference. Python execution owns ordinary mapping data. Native
    # execution owns one typed store; these mappings become explicit,
    # lazily materialized I/O views. Exposed mutable channels are
    # synchronized at the next boundary. Snapshots clone that store, and
    # rollback preserves mapping identities.

    # --- search state: tracker warm start and custody --------------------
    last_master_face: list = field(default_factory=lambda: [None])
    last_master_xieta: list = field(default_factory=lambda: [None])
    rev_last_face: "HistoryMap[int]" = field(default_factory=lambda: HistoryMap())
    rev_entry_normal: "HistoryMap[int]" = field(default_factory=lambda: HistoryMap())
    rev_reset_flag: list = field(default_factory=lambda: [False])

    # last_master_face   cell: np.ndarray, per-node last plate face id
    #                    (forward tracker hint)
    # last_master_xieta  cell: np.ndarray, per-node (xi, eta) warm start on
    #                    that face
    # rev_last_face      plate slave node -> bullet master face id (reverse
    #                    slip custody)
    # rev_entry_normal   plate slave node -> normal of the last accepted
    #                    bullet face
    # rev_reset_flag     cell: this step is a periodic re-search step
    #                    (diagnostic)

    # --- run-cumulative search diagnostics -------------------------------
    rev_filt_stats: dict = field(
        default_factory=lambda: {"total": 0, "on_reset": 0, "reset_steps": 0, "nodes_on_reset": 0}
    )

    # rev_filt_stats  how often the reverse entry-normal filter changed the
    #                 argmin, and on re-search steps

    # --- dispatcher state ------------------------------------------------
    last_step: list = field(default_factory=lambda: [-1])
    recall_warned: list = field(default_factory=lambda: [False])
    prev_coords: list = field(default_factory=lambda: [None])
    prev_damp_force: list = field(default_factory=lambda: [None])
    damp_stats: dict = field(
        default_factory=lambda: {"injection_events": 0, "injection_energy": 0.0, "min_work": 0.0}
    )

    def __post_init__(self) -> None:
        # Construction only: published objects/maps/cells are never
        # rebound.
        for name, value in self.engage.items():
            if not isinstance(value, HistoryMap):
                self.engage[name] = HistoryMap(value)
        for name in (
            "slip_history",
            "slip_normal",
            "slip_frame",
            "slip_stored_E",
            "ft_nodal_prev",
            "normal_force_prev",
            "gap_prev",
            "rev_last_face",
            "rev_entry_normal",
        ):
            value = getattr(self, name)
            mapping = (
                PairHistoryMap
                if name
                in ("slip_history", "slip_normal", "slip_frame", "slip_stored_E", "ft_nodal_prev")
                else HistoryMap
            )
            if not isinstance(value, mapping):
                object.__setattr__(self, name, mapping(value))
        for name in ("last_master_face", "last_master_xieta", "prev_coords", "prev_damp_force"):
            value = getattr(self, name)
            if not isinstance(value, HistoryCell):
                object.__setattr__(self, name, HistoryCell(value))
        history_storage(self)

    def release_spring(
        self,
        key: tuple[int, int],
        acc: "ContactStepAccum",
        displacement: npt.NDArray[np.float64],
        kernels: "ContactKernels",
        *,
        removal_event: bool = False,
        endpoint_work: Callable[..., Any] | None = None,
    ) -> tuple[float, float]:
        """Close one stick spring and return its energy and half-work in J.

        Check the removal energy and evaluate work before discarding any
        history. A classified pair closure accounts for deletion separately
        after summing the normal and tangential energies.
        """
        energy = self.slip_stored_E.get(key, 0.0)
        if removal_event and (not math.isfinite(energy) or energy < 0.0):
            raise ValueError("invalid removed tangential storage")
        work = slip_key_release(
            self.ft_nodal_prev.get(key),
            displacement,
            nodal_work=kernels.nodal_work,
            endpoint_work=endpoint_work,
        )
        self.slip_history.pop(key, None)
        self.slip_stored_E.pop(key, None)
        self.slip_normal.pop(key, None)
        self.slip_frame.pop(key, None)
        self.ft_nodal_prev.pop(key, None)
        if removal_event:
            acc.deletion_E += energy
        acc.released_Et += energy
        acc.book_tangential_release_work(work)
        return energy, work

    def finish_step(
        self,
        active_nodes: set[int],
        *,
        step: int,
        time: float,
        grace_time: float,
        acc: "ContactStepAccum",
        displacement: npt.NDArray[np.float64],
        kernels: "ContactKernels",
        close_pair: Callable[..., Any],
        removal_event: bool = False,
        endpoint_work: Callable[..., Any] | None = None,
    ) -> None:
        """Close inactive pairs; prune expired history in canonical order.

        ``close_pair(node)`` owns geometry-dependent closure and records.
        This state owner handles custody and released tangential work,
        independently of search direction. Active pairs and search hints
        within grace survive.
        """
        for node in [n for n in self.engage["last_active"] if n not in active_nodes]:
            close_pair(node)
        engage_prune(self.engage, step, time, acc=acc, grace_time=grace_time)
        for node in list(self.normal_force_prev):
            if node not in self.engage["last_active"]:
                self.normal_force_prev.pop(node, None)
        for key in list(self.slip_history.keys()):
            if key[0] not in self.engage["last_active"]:
                self.release_spring(
                    key,
                    acc,
                    displacement,
                    kernels,
                    removal_event=removal_event,
                    endpoint_work=endpoint_work,
                )
        for node in list(self.rev_last_face.keys()):
            if node not in self.engage["last_active"]:
                self.rev_last_face.pop(node, None)
                self.rev_entry_normal.pop(node, None)

    def stored_energy(self, active_nodes: set[int]) -> tuple[float, ...]:
        """Return total spring storage and its inactive-pair check."""
        stored = sum(self.engage["E"].values()) + sum(self.slip_stored_E.values())
        inactive = sum(
            value for node, value in self.engage["E"].items() if node not in active_nodes
        ) + sum(value for key, value in self.slip_stored_E.items() if key[0] not in active_nodes)
        return stored, inactive

    # last_step        cell: the step the contact solve last ran on
    # recall_warned    cell: has the "called twice in one step" warning
    #                  fired
    # prev_coords      cell: nodal coordinates at the last completed
    #                  interval
    # prev_damp_force  cell: the damping force assembled at that endpoint
    # damp_stats       cumulative damping-work diagnostic


@dataclass(frozen=True, slots=True)
class OnsetObservation:
    """One onset observation of a slave node: signed gap and pair identity.

    Written for an admitted pair or for a grazing candidate; a grazing
    write is an observation, not a force transaction. Nothing of the
    previous configuration is stored (no closest point, no normal): it
    could not be compared with the current one; the same face is the same
    gap function, whatever rigid motion the pair underwent.
    """

    step: int
    signed_gap: float
    face: "_ID"
    weights: np.ndarray
    vertices: np.ndarray


def _immutable_history_value(
    value: object,
) -> bool:
    """Only values whose callers cannot edit a retained leaf in place."""
    return type(value) in (type(None), bool, int, float, complex, str, bytes) or (
        type(value) is tuple and all(_immutable_history_value(v) for v in value)
    )


def _bound_name(name: str | None) -> str:
    if name is None:
        raise RuntimeError("contact history storage has no channel name")
    return name


class HistoryStorage:
    """One history authority; Python mappings are lazy explicit I/O views.

    Exposing a mutable value marks its channel for import at the next
    native boundary, so even an in-place NumPy edit cannot leave the engine
    stale. Native-to-native steps and native snapshots do not decode those
    channels.
    """

    def __init__(self) -> None:
        self.backend: _NativeHistory | None = None
        self.channels: dict[str, HistoryMap | HistoryCell] = {}
        self.exposed: set[str] = set()

    def flush(self) -> None:
        if self.backend is not None and self.exposed:
            self.exposed = {
                name
                for name in self.exposed
                if self.channels[name]._generation == self.backend.generation
            }
            if self.exposed:
                self.backend.update_channels(
                    {name: self.channels[name]._data for name in self.exposed}
                )
                # Scalar writes become clean after publication. Borrowed
                # mutable leaves can change without another mapping access,
                # so retain their writeback obligation until the native
                # generation changes.
                self.exposed = {
                    name for name in self.exposed if self.channels[name]._has_mutable_values()
                }

    def __deepcopy__(self, memo: dict[int, Any]) -> "HistoryStorage":
        self.flush()
        result = HistoryStorage()
        memo[id(self)] = result
        if self.backend is not None:
            result.backend = self.backend.clone()
        return result


class HistoryMap(MutableMapping[_K, Any]):
    """Insertion-ordered map, Python-backed until the native lane starts.

    Its identity survives native commits, restoration and migration.
    Materialized leaves retain ordinary Python lifetime/mutation semantics.
    No raw view points into a vector which the next native transaction
    could resize.
    """

    def __init__(self, values: dict[Any, Any] | tuple[()] = ()) -> None:
        self._data: dict[_K, Any] = dict(values)
        self._storage: HistoryStorage | None = None
        self._name: str | None = None
        self._generation = -1

    def _materialize(self, *, expose: bool = True) -> "dict[_K, Any]":
        storage = self._storage
        if storage is not None and storage.backend is not None:
            if self._generation != storage.backend.generation:
                data = storage.backend.channel(_bound_name(self._name))
                if not isinstance(data, dict):
                    raise TypeError("expected a sparse contact history map")
                self._data = data
                self._generation = storage.backend.generation
                storage.exposed.discard(self._name)
            if expose:
                storage.exposed.add(_bound_name(self._name))
        return self._data

    def _has_mutable_values(self) -> bool:
        return any(not _immutable_history_value(value) for value in self._data.values())

    def __getitem__(self, key: "_K") -> Any:
        value = self._materialize(expose=False)[key]
        storage = self._storage
        if (
            storage is not None
            and storage.backend is not None
            and not _immutable_history_value(value)
        ):
            storage.exposed.add(_bound_name(self._name))
        return value

    def __setitem__(self, key: "_K", value: Any) -> None:
        self._materialize()[key] = value

    def __delitem__(self, key: "_K") -> None:
        del self._materialize()[key]

    def __iter__(self) -> "Iterator[_K]":
        storage = self._storage
        if (
            storage is not None
            and storage.backend is not None
            and self._generation != storage.backend.generation
        ):
            return iter(storage.backend.keys(_bound_name(self._name)))
        return iter(self._data)

    def __len__(self) -> int:
        storage = self._storage
        if (
            storage is not None
            and storage.backend is not None
            and self._generation != storage.backend.generation
        ):
            return storage.backend.size(_bound_name(self._name))
        return len(self._data)

    def items(self) -> "ItemsView[_K, Any]":
        return self._materialize().items()

    def values(self) -> "ValuesView[Any]":
        return self._materialize().values()

    def clear(self) -> None:
        self._data = {}
        storage = self._storage
        if storage is not None and storage.backend is not None:
            self._generation = storage.backend.generation
            storage.exposed.add(_bound_name(self._name))

    def copy(self) -> "dict[_K, Any]":
        return dict(self._materialize())

    def __deepcopy__(self, memo: dict[int, Any]) -> "HistoryMap[_K]":
        result = type(self)()
        memo[id(self)] = result
        if self._storage is not None:
            result._storage = copy.deepcopy(self._storage, memo)
            result._name = _bound_name(self._name)
            result._storage.channels[result._name] = result
        if result._storage is None or result._storage.backend is None:
            result._data = copy.deepcopy(self._data, memo)
        return result

    def __reduce__(self) -> "tuple[type[HistoryMap], tuple[dict[Any, Any]]]":
        # Serialization is an explicit I/O boundary, not a native snapshot.
        return type(self), (dict(self._materialize()),)


class PairHistoryMap(HistoryMap[tuple[int, int]]):
    """Pair-keyed history with a lazy, insertion-ordered per-node index.

    Values remain owned by HistoryMap. The index follows mapping mutations
    and is invalidated on native generation/storage changes or detached
    data replacement (rollback and remapping). It never caches physical
    values or field geometry.
    """

    def __init__(self, values: dict[Any, Any] | tuple[()] = ()) -> None:
        super().__init__(values)
        self._invalidate_index()

    def _invalidate_index(self) -> None:
        self._node_index: _NodeIndex | None = None
        self._index_data: dict[tuple[int, int], Any] | None
        self._index_backend: _NativeHistory | None
        self._index_generation: int | None
        self._index_data = self._index_backend = self._index_generation = None

    def _backend(self) -> "_NativeHistory | None":
        return None if self._storage is None else self._storage.backend

    def _current_index(self) -> "_NodeIndex | None":
        backend = self._backend()
        if (
            self._index_data is self._data
            and self._index_backend is backend
            and self._index_generation == (None if backend is None else backend.generation)
        ):
            return self._node_index
        return None

    def _materialize(self, *, expose: bool = True) -> dict[tuple[int, int], Any]:
        previous = self._data
        result = super()._materialize(expose=expose)
        if self._data is not previous:
            self._invalidate_index()
        return result

    def node_keys(self, node: int) -> tuple[tuple[int, int], ...]:
        index = self._current_index()
        if index is None:
            index = {}
            for key in self:
                index.setdefault(key[0], {})[key] = None
            self._node_index = index
            self._index_data = self._data
            self._index_backend = self._backend()
            self._index_generation = (
                None if self._index_backend is None else self._index_backend.generation
            )
        # Detached keys permit safe pop/set iteration, preserving the order
        # in which a full mapping scan would encounter this node's
        # histories.
        return tuple(index.get(node, ()))

    def __setitem__(self, key: tuple[int, int], value: Any) -> None:
        super().__setitem__(key, value)
        index = self._current_index()
        if index is not None and isinstance(key, tuple) and key:
            index.setdefault(key[0], {})[key] = None
        else:
            self._invalidate_index()

    def __delitem__(self, key: tuple[int, int]) -> None:
        super().__delitem__(key)
        index = self._current_index()
        if index is not None:
            keys = index[key[0]]
            del keys[key]
            if not keys:
                del index[key[0]]
        else:
            self._invalidate_index()

    def clear(self) -> None:
        super().clear()
        self._invalidate_index()


def history_keys_for_node(
    mapping: Mapping[tuple[int, int], Any], node: int
) -> tuple[tuple[int, int], ...]:
    """Return a node's keys from an indexed channel or ordinary mapping."""
    if isinstance(mapping, PairHistoryMap):
        return mapping.node_keys(node)
    return tuple(key for key in mapping if key[0] == node)


def nodal_episode_loaded(state: "ContactState", node: int) -> bool:
    """Whether an existing episode carries conservative energy or force.

    Total-force Coulomb friction can retain a tangential spring while the
    normal spring is unloaded. Check its endpoint force too: a
    representable force need not have a representable squared-energy value.
    Pair channels use their existing per-node indices, never a full scan
    for each query. The memoryless normal damper has no conservative
    history in this test.
    """
    engage = state.engage
    if node not in engage["Kn"]:
        return False
    if float(engage["E"].get(node, 0.0)) > 0.0 or float(engage["fn_prev"].get(node, 0.0)) > 0.0:
        return True
    for key in history_keys_for_node(state.slip_stored_E, node):
        if float(state.slip_stored_E[key]) > 0.0:
            return True
    for key in history_keys_for_node(state.ft_nodal_prev, node):
        if any(
            component != 0.0 for force in state.ft_nodal_prev[key].values() for component in force
        ):
            return True
    return False


class HistoryCell(list):
    """Identity-stable one-array I/O cell; native steps need not expose it.

    Reads return detached writable storage with the same conservative
    writeback contract as HistoryMap. No Python array points into a
    resizable C++ vector.
    """

    def __init__(self, values: "Sequence[_Leaf]" = (None,)) -> None:
        super().__init__([None])
        (self._data,) = values
        self._storage: HistoryStorage | None = None
        self._name: str | None = None
        self._generation = -1

    def _materialize(self) -> npt.NDArray[Any] | None:
        storage = self._storage
        if storage is not None and storage.backend is not None:
            if self._generation != storage.backend.generation:
                data = storage.backend.channel(_bound_name(self._name))
                if isinstance(data, dict):
                    raise TypeError("expected a contact history array or None")
                self._data = data
                self._generation = storage.backend.generation
                storage.exposed.discard(self._name)
            if not _immutable_history_value(self._data):
                storage.exposed.add(_bound_name(self._name))
        return self._data

    def _has_mutable_values(self) -> bool:
        return not _immutable_history_value(self._data)

    if TYPE_CHECKING:

        @overload
        def __getitem__(self, index: "SupportsIndex", /) -> "_Leaf": ...
        @overload
        def __getitem__(self, index: slice, /) -> "list[_Leaf]": ...

    def __getitem__(self, index: "SupportsIndex | slice") -> "_Leaf | list[_Leaf]":
        return [self._materialize()][index]

    if TYPE_CHECKING:

        @overload
        def __setitem__(self, index: "SupportsIndex", value: "_Leaf", /) -> None: ...
        @overload
        def __setitem__(self, index: slice, value: "Iterable[_Leaf]", /) -> None: ...

    def __setitem__(self, index: "SupportsIndex | slice", value: Any) -> None:
        # A replacement is an input, not a read of the previous native
        # array.
        values: list[_Leaf] = [None]
        values[index] = value
        if len(values) != 1:
            raise ValueError("contact history cells contain exactly one value")
        if isinstance(index, slice) and not range(1)[index]:
            return
        self._data = values[0]
        storage = self._storage
        if storage is not None and storage.backend is not None:
            self._generation = storage.backend.generation
            storage.exposed.add(_bound_name(self._name))

    def __iter__(self) -> Iterator[npt.NDArray[Any] | None]:
        return iter([self._materialize()])

    def __reversed__(self) -> Iterator[npt.NDArray[Any] | None]:
        return iter([self._materialize()])

    def __copy__(self) -> "HistoryCell":
        # A detached cell shares its leaf, like a shallow list copy.
        return HistoryCell([self._materialize()])

    def __add__(self, other: "list[_T]") -> "list[_Leaf | _T]":
        return self.copy() + other

    def __radd__(self, other: "list[_T]") -> "list[_Leaf | _T]":
        return other + self.copy()

    def __mul__(self, count: "SupportsIndex") -> "list[_Leaf]":
        return self.copy() * count

    __rmul__ = __mul__

    def __lt__(self, other: list[Any]) -> bool:
        return self.copy() < other

    def __le__(self, other: list[Any]) -> bool:
        return self.copy() <= other

    def __gt__(self, other: list[Any]) -> bool:
        return self.copy() > other

    def __ge__(self, other: list[Any]) -> bool:
        return self.copy() >= other

    def __repr__(self) -> str:
        return repr([self._materialize()])

    def copy(self) -> "list[_Leaf]":
        return [self._materialize()]

    def __eq__(self, other: object) -> bool:
        return self.copy() == other

    def __ne__(self, other: object) -> bool:
        return not self == other

    def __contains__(self, value: object) -> bool:
        return value in self.copy()

    def count(self, value: object) -> int:
        values: list[object] = [self._materialize()]
        return values.count(value)

    def index(self, value: object, *args: "SupportsIndex") -> int:
        values: list[object] = [self._materialize()]
        return values.index(value, *args)

    def _fixed_size(self, *args: object) -> NoReturn:
        raise TypeError("contact history cells have fixed size; replace cell[0]")

    append = clear = extend = insert = pop = remove = __delitem__ = __iadd__ = __imul__ = (
        _fixed_size
    )

    def reverse(self) -> None:
        pass  # one element

    def sort(self, *, key: Callable[..., Any] | None = None, reverse: bool = False) -> None:
        # One element cannot move; still evaluate key and validate
        # arguments exactly as list.sort does (including user callback
        # exceptions).
        self.copy().sort(key=key, reverse=reverse)

    def __deepcopy__(self, memo: dict[int, Any]) -> "HistoryCell":
        result = HistoryCell()
        memo[id(self)] = result
        if self._storage is not None:
            result._storage = copy.deepcopy(self._storage, memo)
            result._name = _bound_name(self._name)
            result._storage.channels[result._name] = result
        if result._storage is None or result._storage.backend is None:
            result._data = copy.deepcopy(self._data, memo)
        return result

    def __reduce__(self) -> "tuple[type[HistoryCell],tuple[list[npt.NDArray[Any] | None]]]":
        return HistoryCell, ([self._materialize()],)


def history_storage(state: "ContactState") -> "HistoryStorage":
    """Bind a new or deserialized state's existing mapping objects."""
    first: HistoryMap[int] = state.engage["g"]
    if first._storage is not None:
        return first._storage
    storage = HistoryStorage()
    channels = [("engage." + name, channel) for name, channel in state.engage.items()]
    channels += [
        (name, getattr(state, name))
        for name in (
            "slip_history",
            "slip_normal",
            "slip_frame",
            "slip_stored_E",
            "ft_nodal_prev",
            "normal_force_prev",
            "gap_prev",
            "rev_last_face",
            "rev_entry_normal",
            "last_master_face",
            "last_master_xieta",
            "prev_coords",
            "prev_damp_force",
        )
    ]
    for name, channel in channels:
        channel._storage, channel._name = storage, name
        storage.channels[name] = channel
    return storage


def native_history(state: "ContactState", extension: ModuleType) -> "_NativeHistory":
    # Native and Python histories share the required episode K_n channel.
    storage = history_storage(state)
    backend = storage.backend
    if backend is None:
        backend = extension.NativeHistoryStore(state, OnsetObservation)
        if backend is None:
            raise RuntimeError("native contact history creation returned no storage")
        storage.backend = backend
    storage.flush()
    return backend


def history_support(state: "ContactState", n: int | None = None) -> tuple[set[int], ...]:
    """Return the ONE history support: (faces, nodes) holding any history.

    The forward search keeps every node of it searchable.
    """
    return _history_support(state, existing_native_history(state), n)


def _history_support(
    state: "ContactState", backend: "_NativeHistory | None", n: int | None = None
) -> tuple[set[int], ...]:
    """Read one synchronized history without re-import or endpoint export.

    The caller owns the read-only query boundary. None selects Python-owned
    channels; a native handle has already received exposed mutable views.
    """
    from itertools import chain
    from operator import itemgetter

    if backend is not None:
        faces, nodes = backend.support()
        return (
            set(int(f) for f in faces),
            set(int(v) for v in nodes) | set(int(v) for v in _native_damped_nodes(backend, n)),
        )
    s = state
    nodes = set(s.rev_entry_normal) | set(s.rev_last_face)
    faces = set(s.rev_last_face.values())
    nodes.update(map(int, chain.from_iterable(s.engage.values())))
    faces.update(int(v) for v in s.engage["face"].values() if int(v) >= 0)
    nodes.update(map(int, chain.from_iterable(s.engage["verts"].values())))
    pairs = set().union(
        s.slip_history, s.slip_normal, s.slip_frame, s.slip_stored_E, s.ft_nodal_prev
    )
    for vertices, _ in s.slip_frame.values():
        nodes.update(map(int, vertices))
    nodes.update(map(int, map(itemgetter(0), pairs)))
    for node, face in pairs:
        if int(face) >= 0:
            faces.add(int(face))
        elif int(face) != -1 or s.engage["face"].get(node) != -1:
            raise ValueError("negative contact facet without a body-episode handoff")
    for node, obs in s.gap_prev.items():
        nodes.add(int(node))
        faces.add(obs.face)
        nodes.update(map(int, obs.vertices))
    nodes.update(
        map(int, chain.from_iterable(chain(s.normal_force_prev.values(), s.ft_nodal_prev.values())))
    )
    nodes.update(int(v) for v in _damped_nodes(state, n))
    return set(int(f) for f in faces), set(int(v) for v in nodes)


def _damped_nodes(state: "ContactState", n: int | None = None) -> npt.NDArray[np.int64]:
    """Return the nodes with a non-zero previous damping force.

    A native backend answers with node ids (cpp state.hpp damped_support):
    the endpoint array is never exported for it.
    """
    backend = existing_native_history(state)
    if backend is not None:
        return _native_damped_nodes(backend, n)
    damping = state.prev_damp_force[0]
    if damping is None:
        return np.zeros(0, dtype=np.int64)
    damping = np.asarray(damping)
    if n is not None and damping.size != 3 * int(n):
        raise ValueError("contact damping endpoint layout differs from the node count")
    return np.nonzero(np.any(damping.reshape(3, -1) != 0, axis=0))[0]


def _native_damped_nodes(backend: "_NativeHistory", n: int | None = None) -> npt.NDArray[np.int64]:
    """Read sparse damping support from a synchronized native owner."""
    nodes, size = backend.damped_nodes()
    if n is not None and size and size != 3 * int(n):
        raise ValueError("contact damping endpoint layout differs from the node count")
    return np.fromiter(sorted(nodes), dtype=np.int64)


def history_nodes(state: "ContactState", n: int | None = None) -> npt.NDArray[np.int64]:
    """Return history_support's nodes as an int64 array."""
    backend = existing_native_history(state)
    if backend is not None:
        nodes = backend.support()[1]
        return np.union1d(
            np.fromiter((int(v) for v in nodes), dtype=np.int64, count=len(nodes)),
            _native_damped_nodes(backend, n),
        )
    return np.fromiter(_history_support(state, None, n)[1], dtype=np.int64)


def existing_native_history(state: "ContactState") -> "_NativeHistory | None":
    """Synchronize exposed views without creating a native backend."""
    storage = history_storage(state)
    storage.flush()
    return storage.backend


def tracker_initialized(state: "ContactState", name: str = "last_master_face") -> bool:
    cell = getattr(state, name)
    storage = history_storage(state)
    if storage.backend is None or cell._generation == storage.backend.generation:
        return cell._data is not None
    return storage.backend.has_tracker


def restore_contact_state(
    target: "ContactState", source: "ContactState", *, keep_kinematic_cell: bool = False
) -> None:
    """Restore one history authority, keeping published mapping IDs."""
    source_storage = history_storage(source)
    source_storage.flush()
    target_storage = history_storage(target)
    backend = None if source_storage.backend is None else source_storage.backend.clone()
    values = (
        {name: copy.deepcopy(channel._data) for name, channel in source_storage.channels.items()}
        if backend is None
        else {}
    )
    target_storage.backend = backend
    target_storage.exposed.clear()
    for name, channel in target_storage.channels.items():
        channel._data = values.get(name, None if isinstance(channel, HistoryCell) else {})
        if isinstance(channel, PairHistoryMap):
            channel._invalidate_index()
        channel._generation = -1
    sparse = {"engage"} | {
        name for name in target_storage.channels if not name.startswith("engage.")
    }
    for description in fields(target):
        name = description.name
        if name in sparse or (name == "kin_planes" and keep_kinematic_cell):
            continue
        old, new = getattr(target, name), copy.deepcopy(getattr(source, name))
        if isinstance(old, dict):
            old.clear()
            old.update(new)
        else:
            old[:] = new


def _validate_contact_maps(nodes: "_Remap", faces: "_Remap", n_nodes: int | None = None) -> None:
    """Check that relabeling is injective, with no lossy ID conversion."""

    def integer(value: "_ID") -> bool:
        return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))

    if n_nodes is not None and (not integer(n_nodes) or n_nodes < 0):
        raise ValueError("contact node count must be a nonnegative integer")
    max_id, max_face = np.iinfo(np.int64).max, np.iinfo(np.int32).max
    for name, mapping in (("node", nodes), ("face", faces)):
        targets = set()
        for old, new in mapping.items():
            if not integer(old) or not integer(new) or min(old, new) < 0 or max(old, new) > max_id:
                raise ValueError("contact maps require nonnegative int64 identities")
            if new in targets:
                raise ValueError("contact " + name + " map must be injective")
            targets.add(new)
            if n_nodes is not None and (
                (name == "node" and new >= n_nodes) or (name == "face" and new > max_face)
            ):
                raise ValueError("contact dense map target out of range")


def remap_contact_channels(state: "ContactState", nodes: "_Remap", faces: "_Remap") -> None:
    """Relabel sparse physical channels without dense endpoint arrays.

    Maps take OLD local indices to NEW ones. Missing physical support
    refuses; physical values and dictionary insertion order are unchanged.
    """
    _validate_contact_maps(nodes, faces)
    backend = existing_native_history(state)
    if backend is not None:
        backend.remap(nodes, faces)
        return
    for channel, mapped in _mapped_contact_channels(state, nodes, faces):
        channel._data = mapped
        if isinstance(channel, PairHistoryMap):
            channel._invalidate_index()


def _mapped_contact_channels(
    state: "ContactState", nodes: "_Remap", faces: "_Remap"
) -> "list[tuple[HistoryMap, dict[Any, Any]]]":
    """Prepare every sparse replacement before publishing any of them."""
    pending: list[tuple[HistoryMap, dict[Any, Any]]] = []

    def force_map(
        value: dict[int, npt.NDArray[np.float64]],
    ) -> "dict[_ID, npt.NDArray[np.float64]]":
        return {nodes[int(n)]: force for n, force in value.items()}

    def pair_key(key: tuple[int, int]) -> "tuple[_ID, _ID]":
        node, face = map(int, key)
        if face == -1 and state.engage["face"].get(node) == -1:
            return nodes[node], -1
        return nodes[node], faces[face]

    for name, channel in state.engage.items():
        mapped: dict[_ID, Any] = {}
        for node, value in channel.items():
            if name == "face":
                value = faces[int(value)] if int(value) >= 0 else int(value)
            elif name == "verts":
                value = np.asarray([nodes[int(v)] for v in value], dtype=np.int64)
            mapped[nodes[int(node)]] = value
        pending.append((channel, mapped))
    for name in ("slip_history", "slip_normal", "slip_stored_E", "ft_nodal_prev"):
        channel = getattr(state, name)
        pair_values = {
            pair_key(key): (force_map(value) if name == "ft_nodal_prev" else value)
            for key, value in channel.items()
        }
        pending.append((channel, pair_values))
    frames = {
        pair_key(key): (np.asarray([nodes[int(v)] for v in value[0]], dtype=np.int64), value[1])
        for key, value in state.slip_frame.items()
    }
    pending.append((state.slip_frame, frames))
    normal_forces = {
        nodes[int(node)]: force_map(value) for node, value in state.normal_force_prev.items()
    }
    pending.append((state.normal_force_prev, normal_forces))
    gaps = {
        nodes[int(node)]: OnsetObservation(
            obs.step,
            obs.signed_gap,
            faces[obs.face],
            obs.weights,
            np.asarray([nodes[int(v)] for v in obs.vertices], dtype=np.int64),
        )
        for node, obs in state.gap_prev.items()
    }
    pending.append((state.gap_prev, gaps))
    for name in ("rev_last_face", "rev_entry_normal"):
        channel = getattr(state, name)
        reverse = {
            nodes[int(node)]: (faces[int(value)] if name == "rev_last_face" else value)
            for node, value in channel.items()
        }
        pending.append((channel, reverse))
    return pending


def remap_contact_state(
    state: "ContactState",
    nodes: Mapping[int, int | np.integer[Any]],
    faces: Mapping[int, int | np.integer[Any]],
    n_nodes: int,
    previous_coords: npt.NDArray[np.float64] | None,
) -> None:
    """Relabel persistent sparse channels, trackers and endpoint arrays.

    Only unused tracker slots may disappear. Previous coordinates come from
    physical vertex owners, including newly arrived ghosts.
    """
    _validate_contact_maps(nodes, faces, n_nodes)
    if previous_coords is not None and np.shape(previous_coords) != (n_nodes, 3):
        raise ValueError("contact previous coordinates must have shape (n_nodes,3)")
    old_nodes = np.asarray(tuple(nodes), dtype=np.int64)
    new_nodes = np.asarray(tuple(nodes.values()), dtype=np.int64)
    # Prepare external endpoints BEFORE native history commits too. Invalid
    # damping support must not leave a half-remapped native generation.
    old_damp = state.prev_damp_force[0]
    new_damp = None
    if old_damp is not None:
        if np.ndim(old_damp) != 1 or len(old_damp) % 3:
            raise ValueError("contact damping endpoint must be component-major")
        old_damp = old_damp.reshape(3, -1)
        new_damp = np.zeros((3, n_nodes))
        new_damp[:, new_nodes] = old_damp[:, old_nodes]
    backend = existing_native_history(state)
    if backend is not None:
        backend.remap(nodes, faces, n_nodes)
    else:
        old_face, old_xi = state.last_master_face[0], state.last_master_xieta[0]
        new_face, new_xi = np.full(n_nodes, -1, dtype=np.int32), np.zeros((n_nodes, 2))
        if old_face is not None:
            if np.ndim(old_face) != 1 or np.shape(old_xi) != (len(old_face), 2):
                raise ValueError("contact tracker shapes disagree")
            tracked_faces = old_face[old_nodes]
            tracked = tracked_faces >= 0
            new_face[new_nodes[tracked]] = np.asarray(
                [faces[int(f)] for f in tracked_faces[tracked]], dtype=np.int32
            )
            new_xi[new_nodes] = old_xi[old_nodes]
        pending = _mapped_contact_channels(state, nodes, faces)
        for channel, mapped in pending:
            channel._data = mapped
            if isinstance(channel, PairHistoryMap):
                channel._invalidate_index()
        state.last_master_face[0], state.last_master_xieta[0] = new_face, new_xi
    if new_damp is not None:
        state.prev_damp_force[0] = new_damp.ravel()
    state.prev_coords[0] = previous_coords


# -------------------------------------------------------------------------
# Stateful contact helpers: ownership contract.

# These functions read NO module state. Everything they touch is a
# parameter: `st` (the selected role's engagement record, see
# engage_state_new), `acc` (the per-call ContactStepAccum) and `grace_time`
# (the physical window N_g h/c). ContactState owns the maps; the helpers
# own the rules: engagement and its pairing identity (face, weights,
# vertices: the material point in any configuration), the state-function
# energies and their booked residues, closure at separation, grace-based
# forgetting, the candidate validator, the deep-pair continuation policy,
# the onset observation and its reuse rule.
# -------------------------------------------------------------------------
# The two tolerances of the custody rules. Private: read by the helpers
# below and by nothing outside this module.
# |sum of closest-point weights - 1| admitted; a bilinear or edge closest
# point is a convex combination
_PARTITION_TOL = 1e-9
_DEEP_CONTINUITY_FRACTION = (
    0.25  # the new closest point may lie this fraction of h_contact from the advected one
)
_MIN_UNSCALED_H = math.sqrt(np.finfo(float).tiny) / _DEEP_CONTINUITY_FRACTION
_MAX_UNSCALED_H = math.sqrt(np.finfo(float).max)


def slip_transport(
    s_prev: npt.ArrayLike, n_prev: npt.ArrayLike | None, n_cur: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Carry a slip vector from the n_prev to the n_cur plane (Rodrigues).

    Norm-preserving, so the stick spring's stored energy does not leak when
    the contact normal turns. A tangent-plane projection can shrink the
    slip norm and remove stored energy; it remains the fallback for a fresh
    key or nearly parallel/antiparallel normals.
    """
    # Scalar copies: OpenBLAS sums a 3-vector dot in an order that
    # depends on the address of the second operand, so the result of this
    # helper must not depend on whether a caller handed it a row view. The
    # solver hands it fresh arrays; the copies make that a property of the
    # function, not of its callers.
    s = np.array(s_prev, dtype=float)
    n1 = np.array(n_cur, dtype=float)
    if n_prev is None:
        return s - float(np.dot(s, n1)) * n1
    n0 = np.array(n_prev, dtype=float)
    axis = np.cross(n0, n1)
    sin_t = float(np.linalg.norm(axis))
    cos_t = float(np.dot(n0, n1))
    if sin_t < 1e-12 or cos_t < -0.999999:
        return s - float(np.dot(s, n1)) * n1
    k = axis / sin_t
    s_rot = s * cos_t + np.cross(k, s) * sin_t + k * float(np.dot(k, s)) * (1.0 - cos_t)
    projected: npt.NDArray[np.float64] = s_rot - float(np.dot(s_rot, n1)) * n1
    return projected  # roundoff residue only


def in_grace(
    step_now: int,
    last_step: int | None,
    t_now: float,
    last_t: float | None,
    grace_time: float,
    jitter_steps: int = 2,
) -> bool:
    """Keep recent pairs by elapsed time or by the step jitter allowance.

    Both clocks must be present and ordered for either allowance.
    """
    try:
        g = float(grace_time)
        if not np.isfinite(g) or g < 0.0:
            return False
        now, last, jitter = _exact_int(step_now), _exact_int(last_step), _exact_int(jitter_steps)
        if now is None or last is None or jitter is None or last_t is None:
            return False
        if not 0 <= last <= now or jitter < 0:
            return False
        elapsed = float(t_now) - float(last_t)
        if not np.isfinite(elapsed) or elapsed < 0.0:
            return False
        return now - last <= jitter or elapsed <= g
    except (TypeError, ValueError, OverflowError):
        return False


def engage_update(
    st: "Mapping[str, HistoryMap[int] | dict[Any, Any]]",
    node: int,
    pen_raw: float,
    face_id: int,
    step_now: int,
    t_now: float,
    *,
    acc: "ContactStepAccum",
    grace_time: float,
    weights: npt.ArrayLike | None = None,
    verts: list[int | np.int64] | None = None,
    offset: bool = True,
    swept: float | None = None,
    crossing: bool = False,
    nodal: Callable[..., Any] | None = None,
    removal_event: bool = False,
) -> float:
    """Advance a node/opposing-body episode with fixed positive K_n [N/m].

    `nodal` returns the reference volume-element stiffness at BIRTH only.
    The gap is the current nearest-boundary depth p (the selection's), z
    = max(p - g0, 0): the birth keeps the swept admission (z = clamp(swept,
    0, p): a crossing from open loads, a static overlap starts unloaded);
    afterwards -- a face change included -- g0 changes only where z = 0. A
    facet reassignment neither re-freezes K_n nor continues or rescales the
    compression. An execution-owned actual zero-motion material removal
    instead commits the least nondecreasing offset that cannot increase
    compression. Validate birth data before changing this node's history.
    Returns z.
    """
    if "Kn" not in st:
        raise ValueError(
            "contact history predates the nodal law; start a fresh run with the migrated "
            "configuration"
        )
    if not offset:
        raise ValueError("the nodal episode requires its passive birth offset")
    if swept is None or not np.isfinite(swept):
        raise ValueError("the overlap offset needs the finite swept approach of the pair")
    truly_new = not in_grace(
        step_now, st["last_active"].get(node), t_now, st["last_active_t"].get(node), grace_time
    )
    born = truly_new or bool(crossing)
    # Compute and validate a new episode's mechanical coefficient before
    # changing that node's history. In particular, an invalid material
    # frame must not leave a partially admitted zero/NaN-stiffness episode.
    stiffness = None
    if born or node not in st["Kn"]:
        if nodal is None:
            raise ValueError("contact birth needs a positive volume-element nodal stiffness")
        stiffness = float(nodal())
        if not np.isfinite(stiffness) or stiffness <= 0.0:
            raise ValueError("nodal contact: the admitted pair has no finite positive stiffness")
    if truly_new:
        # (oblique transfer) Flush residual normal-state energy of the
        # expired state before zeroing (same-step expiry + re-engagement
        # bypasses prune).
        released = st["E"].get(node, 0.0)
        if removal_event:
            if not math.isfinite(released) or released < 0.0:
                raise ValueError("invalid removed normal storage")
            acc.deletion_E += released
        acc.released_E += released
        if pen_raw > 0.0:
            acc.overlap_accepted += pen_raw
            acc.overlap_accepted_n += 1
        # outside the guard: a NaN depth fails it but must reach the
        # maximum
        acc.overlap_accepted_max = _evidence_max(acc.overlap_accepted_max, float(pen_raw))
        st["E"][node] = 0.0
        st["fn_prev"][node] = 0.0
    g = float(max(pen_raw, 0.0))
    if born:
        p_eff = min(max(float(swept), 0.0), g)
        offset_now = g - p_eff
    elif removal_event:
        # Actual same-coordinate material removal can only unload an
        # existing spring. This is a history law, not a numerical
        # face-switch reset.
        offset_now = float(st["g0"][node])
        old_compression = float(st["g"][node])
        if not all(math.isfinite(v) and v >= 0.0 for v in (g, offset_now, old_compression)):
            raise ValueError("material removal needs a finite nonnegative spring state")
        p_eff = max(g - offset_now, 0.0)
        if p_eff > old_compression:
            # Keep an exact offset. Advance one ulp only if rounding down
            # would increase compression at the fixed endpoint.
            offset_now = max(offset_now, g - old_compression)
            p_eff = g - offset_now
            if p_eff > old_compression:
                offset_now = math.nextafter(offset_now, g)
                p_eff = g - offset_now
        if not math.isfinite(offset_now) or p_eff > old_compression:
            raise ValueError("passive material removal offset exceeds its finite compression bound")
    else:
        # Preserve a loaded episode's offset directly. Reconstructing it as
        # g - (g - g0) can erase g0 through cancellation at larger
        # compression.
        offset_now = min(float(st["g0"].get(node, 0.0)), g)
        p_eff = g - offset_now
    st["g0"][node] = offset_now
    g = p_eff
    if stiffness is not None:
        st["Kn"][node] = stiffness
    st["g"][node] = g
    st["face"][node] = face_id
    # (PAIR) the physical pairing identity: face, weights and vertices (the
    # material point in any configuration); the search caches are
    # disposable.
    if weights is not None and verts is not None:
        st["w"][node] = np.array(
            weights, dtype=float
        )  # (PAIR) to advect the closest point by the face's nodal motion
        st["verts"][node] = np.array(verts, dtype=np.int64)
    st["last_active"][node] = step_now
    st["last_active_t"][node] = float(t_now)
    return g


def onset_tau(gap_prev: float | None, pen: float) -> tuple[float, bool]:
    """Return the time of impact as a fraction of the completed interval.

    Returns (tau, has_history): without a usable previous gap tau = 0 (the
    whole interval is charged). The crossing slip uses 1 - tau. The
    friction onset stiffness bound differentiates this fraction from the
    original positive observed gap and raw overlap, and verifies that they
    reproduce tau with this function. Pass the fraction through unchanged:
    clamping it or using an effective offset gap loses that authority. With
    positive friction, a fraction rounded to one is refused because no
    positive contact interval remains resolved. No separate onset impulse
    is applied.
    """
    if gap_prev is None:
        return 0.0, False
    gap_prev = float(gap_prev)
    pen = float(pen)
    if not (np.isfinite(gap_prev) and np.isfinite(pen)) or gap_prev <= 0.0 or pen <= 0.0:
        return 0.0, False
    total = gap_prev + pen
    if math.isfinite(total):
        return gap_prev / total, True
    # The two finite positive gaps can overflow at their sum. Normalize
    # only that exceptional case, retaining the established ordinary
    # rounding.
    scale = max(gap_prev, pen)
    before, after = gap_prev / scale, pen / scale
    return before / (before + after), True


def _exact_int(x: object) -> int | None:
    """Return an exact integer (int or numpy integer, not bool) or None."""
    if isinstance(x, bool) or isinstance(x, (float, np.floating)):
        return None
    if isinstance(x, (int, np.integer)):
        return int(x)
    return None


def _partition_weights(weights: npt.ArrayLike) -> npt.NDArray[np.float64] | None:
    """Return closest-point weights as a partition of unity, else None."""
    try:
        w = np.asarray(weights, dtype=float).reshape(-1)
    except (TypeError, ValueError, AttributeError):
        return None
    if (
        w.size < 3 or not np.all(np.isfinite(w)) or abs(float(w.sum()) - 1.0) > _PARTITION_TOL
    ):  # a contact face has at least three vertices
        return None
    if np.any(w < -_PARTITION_TOL) or np.any(w > 1.0 + _PARTITION_TOL):
        return None
    return w


def _vertex_ids(verts: "_Vertices", n_nodes: int) -> npt.NDArray[np.int64] | None:
    """Return vertex ids as exact integers in [0, n_nodes), else None."""
    try:
        va = np.asarray(verts)
        if va.dtype.kind == "b" or va.dtype.kind == "O" or va.dtype.kind in "SU":
            return None
        vf = va.astype(float).reshape(-1)
    except (TypeError, ValueError, AttributeError):
        return None
    if vf.size == 0 or not np.all(np.isfinite(vf)) or not np.all(vf == np.round(vf)):
        return None
    v = vf.astype(np.int64)
    if np.any(v < 0) or np.any(v >= int(n_nodes)):
        return None
    return v


def pair_material_point(
    weights: npt.NDArray[np.float64],
    verts: "_Vertices",
    cur_coords: npt.ArrayLike,
) -> npt.NDArray[np.float64] | None:
    """Return an accepted pair's CURRENT-configuration material point.

    Valid across any number of missed increments (a grace window); never
    reconstructed from one increment's displacement. Returns a finite (3,)
    array, or None when the evidence is malformed (weights not a partition
    of unity, ids not exact integers in range, coordinates not (n, 3));
    never raises.
    """
    sample = _material_sample(weights, verts, cur_coords)
    return None if sample is None else sample[0]


def _material_sample(
    weights: npt.NDArray[np.float64],
    verts: "_Vertices",
    cur_coords: npt.ArrayLike,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
    """Return the finite point and the support used to compute it."""
    try:
        X = np.asarray(cur_coords, dtype=float)
        if X.ndim != 2 or X.shape[1] != 3:
            return None
        w = _partition_weights(weights)
        v = _vertex_ids(verts, X.shape[0])
        if w is None or v is None or w.shape != v.shape:
            return None
        points = X[v]
        x = triangle_material_point(points, w) if len(w) == 3 else w @ points
    except (TypeError, ValueError, AttributeError, IndexError, OverflowError):
        return None
    return (x, points, w) if np.all(np.isfinite(x)) else None


def candidate_geometry(
    weights: npt.NDArray[np.float64],
    verts: "_Vertices",
    normal: npt.NDArray[np.float64],
    cur_coords: npt.NDArray[np.float64],
    extra_finite: "Iterable[float]" = (),
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
    """Validate a candidate of either direction before any state change.

    Returns (x_cp, n_unit) with the closest point sum_a N_a x_a (current
    coordinates) and the unit face normal, or None when anything is
    malformed: weights not a partition of unity, vertex ids not exact
    integers in range, coordinates not (n, 3), normal not a finite (3,) of
    positive norm, or any scalar in `extra_finite` (distance, gap, dip)
    non-finite. Never raises.
    """
    try:
        x = pair_material_point(weights, verts, cur_coords)
        if x is None:
            return None
        n = _finite3(normal)
        if n is None:
            return None
        ln = float(np.linalg.norm(n))
        if not np.isfinite(ln) or ln <= 1e-14:
            return None
        for e in extra_finite:
            if not np.isfinite(float(e)):
                return None
    except (TypeError, ValueError, AttributeError, IndexError, OverflowError):
        return None
    return x, n / ln


def _within_continuity_limit(
    current: npt.NDArray[np.float64], previous: npt.NDArray[np.float64], h: float
) -> bool:
    """Test query-local distance against the quarter-length limit."""
    with np.errstate(over="ignore", under="ignore"):
        delta = current - previous
        # Scale both operands by the same power of two if the squared
        # threshold could overflow or become subnormal.
        if not _MIN_UNSCALED_H <= h <= _MAX_UNSCALED_H:
            h, exponent = math.frexp(h)
            delta = np.ldexp(delta, -exponent)
        return _norm3_fresh(delta) <= _DEEP_CONTINUITY_FRACTION * h


def onset_history_usable(
    obs: "OnsetObservation | None",
    step_now: int,
    face_new: int,
    cur_coords: npt.ArrayLike,
    xcp_new: npt.NDArray[np.float64],
    h_contact: float,
    *,
    query: npt.NDArray[np.float64],
) -> float | None:
    """Check that a stored onset observation may feed the time of impact.

    World material points are finite validation views, never the distance
    operands. No previous-frame normal is compared. Anything else -> no
    history (tau = 0). Returns the usable signed gap or None; never raises.
    """
    try:
        if obs is None:
            return None
        s_obs, s_now, f_obs, f_new = (
            _exact_int(obs.step),
            _exact_int(step_now),
            _exact_int(obs.face),
            _exact_int(face_new),
        )
        if s_obs is None or s_now is None or f_obs is None or f_new is None:
            return None
        if s_obs < 0 or s_obs != s_now - 1 or f_obs < 0 or f_obs != f_new:
            return None
        g = float(obs.signed_gap)
        h = float(h_contact)
        if not (np.isfinite(g) and np.isfinite(h)) or h <= 0.0:
            return None
        sample = _material_sample(obs.weights, obs.vertices, cur_coords)
        xn, origin = _finite3(xcp_new), _finite3(query)
        if sample is None or xn is None or origin is None:
            return None
        _, points, weights = sample
        old = material_residual(points, weights, origin)
        return g if _within_continuity_limit(xn, old, h) else None
    except (TypeError, ValueError, AttributeError, ArithmeticError):
        return None


def _finite3(v: npt.ArrayLike | None) -> npt.NDArray[np.float64] | None:
    """Return a (3,) array of finite floats, or None.

    A COPY (see slip_transport): its norm is then that of an aligned array.
    """
    try:
        a = np.array(v, dtype=float)
    except (TypeError, ValueError):
        return None
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        return None
    return a


def deep_policy(
    reason: str,
    last_active: int | None,
    last_active_t: float | None,
    step_now: int,
    t_now: float,
    grace_time: float,
    *,
    face_prev: int | None = None,
    face_new: int | None = None,
    neighbors: list[set[int]] | None = None,
    xcp_adv: npt.NDArray[np.float64] | None = None,
    xcp_new: npt.NDArray[np.float64] | None = None,
    h_contact: float = 0.0,
    n_prev: npt.NDArray[np.float64] | None = None,
    n_new: npt.NDArray[np.float64] | None = None,
) -> tuple[bool, ...]:
    """Admission of a selected candidate.

    'ok' admits. 'cone' and 'grazing' are dropped. 'deep' (penetration
    beyond the depth bound) is admitted only as the CONTINUATION of a
    physical pair, every condition PROVEN from finite, structurally valid
    evidence (fail closed: anything malformed, non-finite or missing
    returns (False, False), never raises):
      * h_contact finite and > 0; the pair within its grace (in_grace: the
        physical-time window grace_time or the two-step jitter allowance,
        the last-active step and time both recorded);
      * both face ids valid indices of the neighbour table, and the new
        face is the previous one or one of its edge neighbours;
      * both closest-point vectors finite (3,), in the SAME current
        query-local chart, and |xcp_new - xcp_adv| finite and
        <= _DEEP_CONTINUITY_FRACTION * h_contact. Production supplies the
        original stored/new material stencils relative to that query,
        without subtracting rounded world points;
      * both normals finite (3,) with nonzero norm; after normalisation
        their dot product is finite and > 0.
    Returns (admit, tracked_deep).
    """
    if reason == "ok":
        return True, False
    if reason != "deep":
        return False, False
    try:
        h = float(h_contact)
        if not np.isfinite(h) or h <= 0.0 or last_active is None:
            return False, False
        if not in_grace(step_now, last_active, t_now, last_active_t, grace_time):
            return False, False
        fp, fn = _exact_int(face_prev), _exact_int(face_new)
        if neighbors is None or fp is None or fn is None:
            return False, False
        nfaces = len(neighbors)
        if not (0 <= fp < nfaces and 0 <= fn < nfaces):
            return False, False
        if fn != fp and fn not in neighbors[fp]:
            return False, False
        xa, xn = _finite3(xcp_adv), _finite3(xcp_new)
        if xa is None or xn is None or not _within_continuity_limit(xn, xa, h):
            return False, False
        na, nb = _finite3(n_prev), _finite3(n_new)
        if na is None or nb is None:
            return False, False
        la, lb = math.hypot(*na), math.hypot(*nb)
        if not (np.isfinite(la) and np.isfinite(lb)) or la <= 0.0 or lb <= 0.0:
            return False, False
        # Match the native dot3_fresh summation order at orthogonality.
        with np.errstate(under="ignore"):
            products = (na / la) * (nb / lb)
            c = float(products[0] + products[2] + products[1])
        if not np.isfinite(c) or c <= 0.0:
            return False, False
    except (TypeError, ValueError, ArithmeticError, IndexError):
        return False, False
    return True, True


def cap_potential_density(kn: float, sigma_cap: float, g: float) -> float:
    """Return the potential per unit area of f(g) = min(kn g, sigma_cap).

    Reversible normal law f(g) = min(kn g, sigma_cap) (per pass):
      u(g) = 1/2 kn g^2  for g <= g_c = sigma_cap / kn,
      u(g) = sigma_cap g - sigma_cap^2 / (2 kn)  beyond.

    The state energy of a capped pair is A u(g). Once the cap binds,
    1/2 f g has derivative sigma_cap / 2, half the applied traction, so it
    is not the potential: for kn A = 100, F_c = 10, g = 0.2 it gives 1.0
    whereas the force integral is 1.5. The law
    unloads along the same curve, so it is elastic and u is exact; if the
    cap is ever made dissipative (plastic crushing) this is the one place
    that changes.
    """
    kn = float(kn)
    sigma_cap = float(sigma_cap)
    g = float(g)
    if kn <= 0.0:
        return 0.0
    g_c = sigma_cap / kn
    if g <= g_c:
        return 0.5 * kn * g * g
    return sigma_cap * g - 0.5 * sigma_cap * sigma_cap / kn


def pair_energy_update(
    st: "dict[str, HistoryMap[int]]",
    force_history: "HistoryMap[int]",
    node: int,
    fn: float,
    g_old: float,
    g_new: float,
    current_forces: dict[int, npt.NDArray[np.float64]],
    du_nodes: npt.NDArray[np.float64],
    *,
    E_new: float | None = None,
    nodal_work: Callable[..., Any] | None = None,
    endpoint_work: Callable[..., Any] | None = None,
) -> tuple[float, ...]:
    """Update the normal channel as a STATE FUNCTION, for ANY force law.

    `nodal_work` is the function that sums F_i · Delta-u_i over a force map
    (the signature of nodal_force_work); None means the contact work
    module's own. The solver passes the one its ContactKernels selected.

    E_n := 1/2 fn g_new from the APPLIED force for the linear spring, or
    the POTENTIAL A u(g) passed by the caller as `E_new` when the traction
    cap binds at either endpoint (1/2 fn g is not the potential of a
    saturating law). Two residues are returned so that
    W_nodal + r_stiff - r_weight = dE_n  holds by construction:
      r_stiff  = 1/2 (fn g_old - fn_prev g_new): the secant-stiffness
                 re-marking between the two endpoints. For the uncapped
                 spring fn = kn A g this is exactly 1/2 kn g_old g_new
                 (A_new - A_old), the surface-stretch term: zero to
                 roundoff while the measure is unchanged, and exactly the
                 increment of the state energy A u(g) the trapezoid does
                 not credit when the eroding surface changes the measure of
                 a live pair. With a caller-supplied potential, r_stiff
                 = dE_n - w_scalar, algebraically the same expression for
                 the linear spring and, under the cap, the trapezoid's kink
                 residue of the capped potential (with an unchanged pair
                 measure this is the whole r_stiff; the caller books it as
                 the stiffness re-marking, accounting key areaRemark).
      r_weight = W_nodal - 1/2 (fn_prev + fn)(g_new - g_old): the nodal
                 trapezoid work minus the scalar gap work, i.e. weight,
                 normal and clamp changes between steps.
    Both are booked (r_stiff -> -numerical_work, r_weight
    -> +numerical_work); the applied force is never altered. Re-marking
    uses the applied force, including any cap, rather than the uncapped
    constitutive law.

    A pair's first step uses the same trapezoidal rule with an empty
    previous force map and fn_prev = g_old = 0. This gives scalar work 1/2
    fn g_new and r_weight = 1/2 fn g_prev, where g_prev is the previous
    endpoint gap. The remainder is the quadrature residue across the
    engagement kink and is booked to the onset channel. It is not an
    independent created-energy term. Returns (r_weight, r_stiff).
    """
    if nodal_work is None:
        nodal_work = nodal_force_work
    _pot = E_new is not None
    E_old = float(st["E"].get(node, 0.0))
    E_new = float(E_new) if E_new is not None else 0.5 * float(fn) * float(g_new)
    prev_forces = force_history.get(int(node), {})
    if endpoint_work is None:
        absorb_prev = -0.5 * nodal_work(prev_forces, du_nodes)
        absorb_cur = -0.5 * nodal_work(current_forces, du_nodes)
        work = absorb_prev + absorb_cur
    else:
        work = endpoint_work(prev_forces, current_forces)
    fn_prev = float(st["fn_prev"].get(node, 0.0))
    w_scalar = 0.5 * (fn_prev + float(fn)) * (float(g_new) - float(g_old))
    if not math.isfinite(w_scalar):
        w_scalar = accurate_endpoint_work(
            lambda: (
                (fn_prev, float(g_new), float(g_old), 1, -1),
                (float(fn), float(g_new), float(g_old), 1, -1),
            )
        )
    r_weight = work - w_scalar
    if _pot:
        r_stiff = (E_new - E_old) - w_scalar
    else:
        r_stiff = 0.5 * (float(fn) * float(g_old) - fn_prev * float(g_new))
        if not math.isfinite(r_stiff):
            r_stiff = accurate_endpoint_work(
                lambda: (
                    (float(fn), float(g_old), 0.0, 1, -1),
                    (fn_prev, float(g_new), 0.0, -1, -1),
                )
            )
    st["E"][node] = E_new
    st["fn_prev"][node] = float(fn)
    force_history[int(node)] = scaled_force_map(current_forces, 1.0)
    return r_weight, r_stiff


def tangential_energy_update(
    kt: float,
    A: float,
    s_ret: npt.NDArray[np.float64],
    E_t_old: float,
    ft_prev_nodes: dict[int, npt.NDArray[np.float64]],
    ft_cur_nodes: dict[int, npt.NDArray[np.float64]],
    du_nodes: npt.NDArray[np.float64],
    dD: float,
    *,
    nodal_work: Callable[..., Any] | None = None,
    E_current: float | None = None,
    endpoint_work: Callable[..., Any] | None = None,
) -> tuple[float, ...]:
    """Tangential storage and work for the return-mapped slip.

    E_t = 1/2 kt A |s_ret|^2. In the nodal law A = K_n [N/m], fixed for the
    episode, and kt = K_t/K_n is dimensionless; A is the coefficient
    carrier, not the separately reported tributary area. The nodal
    trapezoid work of the stick force over the completed interval, -1/2
    (F_prev + F_cur) · du, minus (dE_t + dD) is the residue the caller
    books: the weight channel on an ordinary step, the onset channel on a
    crossing step (with an empty previous map and E_t_old = 0, the
    trapezoid uses F_prev = 0, as in the normal channel). The residue holds
    the trapezoid's error on the kinked elastic-then-plateau path of a
    slipping step (the exact path work 1/2 K (b^2 - a^2) + K b (|s_trial|
    - b) is dE_t + dD) plus the weight and normal churn of the moving map.
    Returns (E_t, residue).
    """
    if nodal_work is None:
        nodal_work = nodal_force_work
    E_t = 0.5 * kt * A * float(np.dot(s_ret, s_ret)) if E_current is None else float(E_current)
    w = (
        -0.5 * (nodal_work(ft_prev_nodes, du_nodes) + nodal_work(ft_cur_nodes, du_nodes))
        if endpoint_work is None
        else endpoint_work(ft_prev_nodes, ft_cur_nodes)
    )
    return E_t, w - (E_t - E_t_old) - dD


def slip_key_release(
    ft_prev_nodes: dict[int, npt.NDArray[np.float64]] | None,
    du_nodes: npt.NDArray[np.float64],
    *,
    nodal_work: Callable[..., Any] | None = None,
    endpoint_work: Callable[..., Any] | None = None,
) -> float:
    """Return the half-work of a stick force whose key is being released.

    The force map assembled at the previous endpoint acted over the
    completed interval and the force at this endpoint is zero, so the
    trapezoid is -1/2 F_prev · du; the stored energy E_t_old goes to
    released_Et (the +E_t_old part of the same identity
    W + r = dE_t = -E_t_old), so only this term was missing. Returns the
    work, booked by the caller to the weight channel (tangential share).
    """
    if nodal_work is None:
        nodal_work = nodal_force_work
    return (
        -0.5 * nodal_work(ft_prev_nodes or {}, du_nodes)
        if endpoint_work is None
        else endpoint_work(ft_prev_nodes, None)
    )


def pair_separation_update(
    st: "dict[str, HistoryMap[int]]",
    force_history: "HistoryMap[int]",
    node: int,
    du_nodes: npt.NDArray[np.float64],
    *,
    nodal_work: Callable[..., Any] | None = None,
    endpoint_work: Callable[..., Any] | None = None,
) -> tuple[float, ...]:
    """Close the PHYSICAL state of a tracked pair on a step with no force.

    The spring unloads to zero over the completed interval: the same
    identity as a loaded step, with fn = 0 and g_new = 0,
      W_nodal + r_stiff - r_weight = dE,  dE = -E_old,
      r_weight = W_nodal - w_scalar,  w_scalar = -1/2 fn_prev g_old,
      r_stiff  = dE - w_scalar = -E_old + 1/2 fn_prev g_old,
    where r_stiff vanishes for the uncapped linear spring
    (E_old = 1/2 fn_prev g_old) and is the cap's kink remainder otherwise
    (for kA = 100, F_c = 10, g_old = 0.2 the stored potential is 1.5, the
    trapezoid returns 1.0, and -0.5 must be booked). Books the nodal
    unloading work and its residue (r_weight -> +numerical_work), then E,
    fn_prev and g are zeroed and the cap flag and the endpoint force map
    are dropped. The pairing identity and grace state (face, w, verts,
    last_active) are NOT touched: the pair keeps its grace window, so a
    flickering node does not lose its face. Idempotent: a closed pair
    returns zeros. Returns (r_weight, E_old, r_stiff).
    """
    if nodal_work is None:
        nodal_work = nodal_force_work
    E_old = float(st["E"].get(node, 0.0))
    fn_prev = float(st["fn_prev"].get(node, 0.0))
    g_old = float(st["g"].get(node, 0.0))
    prev_forces = force_history.pop(int(node), None)
    for _d in ("g0", "Kn"):
        if _d in st:
            st[_d].pop(node, None)
    if E_old == 0.0 and fn_prev == 0.0 and g_old == 0.0 and not prev_forces:
        return 0.0, 0.0, 0.0
    absorb_prev = (
        -0.5 * nodal_work(prev_forces or {}, du_nodes)
        if endpoint_work is None
        else endpoint_work(prev_forces, None)
    )
    w_scalar = 0.5 * fn_prev * (0.0 - g_old)
    r_weight = absorb_prev - w_scalar
    r_stiff = (0.0 - E_old) - w_scalar
    st["E"][node] = 0.0
    st["fn_prev"][node] = 0.0
    st["g"][node] = 0.0
    st["cap"].pop(node, None)
    return r_weight, E_old, r_stiff


def engage_prune(
    st: "dict[str, HistoryMap[int]]",
    step_now: int,
    t_now: float,
    *,
    acc: "ContactStepAccum",
    grace_time: float,
) -> None:
    """Forget engagement state out of grace (same rule as admission)."""
    for _n in list(st["last_active"].keys()):
        if not in_grace(
            step_now, st["last_active"][_n], t_now, st["last_active_t"].get(_n), grace_time
        ):
            # (oblique transfer) The residual normal-state energy is work
            # the spring extracted from the bodies and never returned —
            # book it as interface absorption (-> numerical_work) instead
            # of deleting it.
            acc.released_E += st["E"].get(_n, 0.0)
            for _d in ENGAGEMENT_FIELDS:
                if _d in st:
                    st[_d].pop(_n, None)
