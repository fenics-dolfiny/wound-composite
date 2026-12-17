"""Reporting-only capture of listed (step, node) pairs.

One dump per consumed evaluation
(capture_<step>_<ordinal>_rank<rank>_run<UUID>.npz), in two layers:
- PLAIN arrays (readable without reconstructing an engine class): the
  coordinates, all cells (deleted ones included), both bodies' faces
  / owners / Sigma loops, the call-boundary values the evaluation used
  (diag['_capture']: masked lists of the physical passes, the forward
  envelope / history mask, the active node mask), the pre- and
  post-evaluation state as tables (canonical digests per key; the tracker,
  xieta, previous coordinates, rev_last_face and episode Kn / g0 / face
  / last_active explicitly), the lifecycle rows of the rebuild since the
  previous evaluation, the evaluation's raw record rows, and the WITNESS
  (below);
- FROZEN execution-instance inputs for inspecting the captured evaluation:
  the pickled state snapshot inside the dump and the pickled (cfg, setup,
  topo) in a content-addressed blob capture_frozen_<sha>.pkl.gz beside it
  (native objects and local closures dropped: caches the engine rebuilds).

The pre-evaluation state is read at ContactRuntime.evaluate's entry by the
NO-FLUSH reader (read_state): a channel whose view is current (its
generation the backend's) is a deep copy of the view's data, any other one
backend.channel(name) -- never existing_native_history, a flush, or a
HistoryMap access (each would mark a channel exposed or import it).

The witness, a PURE function of the plain arrays (computed online with the
run's kernels under isolated statistics and reproducible with matching
kernels and normalization): for a listed forward node the solve set (the
screen's own predicate with the active / validity filter removed U the
pre-state tracked face's ring U the custody face U the engine's winner),
each face's closest point (face_closest_eval, no warm start) and
certificate [L_f, U2_f] (surface_reference.surface_bounds' per-face
statement: the global subdivision certificate on the bilinear / collapsed
patch, box distance at its budget, less the 64 eps allowance); against the
engine's captured winner: d2_e >= L_w^2 (a distance-bound check),
not_global (d2_e - U2_w > rtol U2_w + atol_w), the bitwise-equal winner and
the solved faces certified nearer (U2_f (1 + rtol) + atol_f < d2_e), and an
identity self-check on every solved face (d2_f >= L_f^2: true by
construction); counts = (hard, not_global, bitwise, nearer, unsound);
'hard' discriminates only on the winners that are not bitwise-equal; U_k
= sqrt(U2) over the body's Sigma (surface_bounds, cap the solve set's
best); the declared cell set D_k = the solved faces' owners U every cell of
the master body, live or dead, whose closed box at x_k meets B(x_k, U_k),
with each cell's verdict by the pure validity function (hex / wedge / tet
validity against hex_ref / wedge_ref / tet_ref of its reference vertices);
the pure masked set of each physical pass (owner verdict or quad validity
not valid, live by activity) beside the engine's own.
"""

import copy
import gzip
import hashlib
import io
import math
import os
import pickle
import types
from collections.abc import Iterable, Iterator, Mapping
from contextlib import suppress
from dataclasses import fields as _fields
from typing import TYPE_CHECKING, Any, BinaryIO

import numpy as np
import numpy.typing as npt

from imppy.contact.record import FW_CAPTURED, WIDTH
from imppy.tools import contact_surface_witness as surface_reference

if TYPE_CHECKING:
    from pathlib import Path

    from imppy.contact.kernels import ContactKernels
    from imppy.contact.setup import ContactSetup, ContactTopology
    from imppy.contact.state import ContactState, HistoryStorage

FORMAT = 1
MAP_CHANNELS = (
    "slip_history",
    "slip_normal",
    "slip_frame",
    "slip_stored_E",
    "ft_nodal_prev",
    "normal_force_prev",
    "gap_prev",
    "rev_last_face",
    "rev_entry_normal",
)
CELL_CHANNELS = ("last_master_face", "last_master_xieta", "prev_coords", "prev_damp_force")
# the channels the round-trip checker reads explicitly (node -> scalar)
EXPLICIT_MAPS = ("rev_last_face", "engage.face", "engage.last_active", "engage.Kn", "engage.g0")
FSELECT_FACE, FSELECT_D2 = 10, 15  # record.forward_selection_row: the winner's face and d2 columns


# ----------------------------------------------------- the no-flush reader
def _storage(state: "ContactState") -> "HistoryStorage | None":
    """Return the state's history storage (None for a bare object)."""
    engage = getattr(state, "engage", None)
    first = engage.get("g") if isinstance(engage, dict) else None
    return getattr(first, "_storage", None)


def read_state(state: "ContactState") -> tuple[dict[str, Any], int]:
    """Read the state as (snapshot, exports) by the no-flush rule."""
    storage = _storage(state)
    if storage is None:
        raise ValueError("capture: the contact state has no history storage")
    backend = storage.backend
    channels, exports = {}, 0
    for name, view in storage.channels.items():
        if backend is None or view._generation == backend.generation:
            channels[name] = copy.deepcopy(view._data)
        else:
            channels[name] = copy.deepcopy(backend.channel(name))
            exports += 1
    plain = {
        f.name: copy.deepcopy(getattr(state, f.name))
        for f in _fields(state)
        if f.name != "engage" and f.name not in MAP_CHANNELS and f.name not in CELL_CHANNELS
    }
    return dict(channels=channels, plain=plain, engage_names=list(state.engage.keys())), exports


def build_state(snapshot: dict[str, Any]) -> "ContactState":
    """Build a Python-owned ContactState holding the snapshot."""
    from imppy.contact.state import ContactState

    ch = snapshot["channels"]
    kw = copy.deepcopy(snapshot["plain"])
    kw["engage"] = {
        name: dict(copy.deepcopy(ch["engage." + name])) for name in snapshot["engage_names"]
    }
    for name in MAP_CHANNELS:
        kw[name] = dict(copy.deepcopy(ch[name]))
    for name in CELL_CHANNELS:
        kw[name] = [copy.deepcopy(ch[name])]
    return ContactState(**kw)


# -------------------------------------------- canonical values and digests
def canonical(v: object) -> object:
    """Return a history value as a nested tuple of primitives."""
    if v is None:
        return ("none",)
    if isinstance(v, (bool, np.bool_)):
        return ("n", np.float64(int(v)).tobytes())
    if isinstance(v, (int, float, np.integer, np.floating)):
        return ("n", np.float64(v).tobytes())
    if isinstance(v, str):
        return ("s", v)
    if hasattr(v, "__dataclass_fields__"):
        return (
            "r",
            type(v).__name__,
            *tuple((f, canonical(getattr(v, f))) for f in v.__dataclass_fields__),
        )
    if isinstance(v, np.ndarray) and v.dtype.kind in "biuf":
        return ("a", v.shape, np.ascontiguousarray(v, dtype=np.float64).tobytes())
    if isinstance(v, (list, tuple, np.ndarray)):
        items = list(v)
        if items and all(
            isinstance(x, (bool, int, float, np.bool_, np.integer, np.floating)) for x in items
        ):
            return ("a", (len(items),), np.asarray(items, dtype=np.float64).tobytes())
        return ("t", *tuple(canonical(x) for x in items))
    if isinstance(v, dict):
        return ("d", *tuple((canonical(k), canonical(x)) for k, x in v.items()))
    raise TypeError(f"capture: no canonical form for {type(v).__name__}")


def digest(v: object) -> npt.NDArray[np.uint8]:
    return np.frombuffer(
        hashlib.blake2b(pickle.dumps(canonical(v), protocol=4), digest_size=16).digest(),
        dtype=np.uint8,
    )


def _key_row(key: int | tuple[int, int], width: int) -> list[int]:
    k = key if isinstance(key, tuple) else (key,)
    row = [int(x) for x in k]
    return row + [-1] * (width - len(row))


def map_table(
    data: Mapping[int | tuple[int, int], Any],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[Any]]:
    """Return keys (k, w) int64, digests (k, 16) uint8 of a history map."""
    keys = list(data.keys()) if data else []
    width = max((len(k) if isinstance(k, tuple) else 1 for k in keys), default=1)
    K = np.asarray([_key_row(k, width) for k in keys], dtype=np.int64).reshape(-1, width)
    D = np.asarray([digest(data[k]) for k in keys], dtype=np.uint8).reshape(-1, 16)
    return K, D


def state_arrays(snapshot: dict[str, Any], prefix: str) -> dict[str, npt.NDArray[Any]]:
    """Return the plain tables of a state snapshot."""
    out = {}
    for name, data in snapshot["channels"].items():
        if name in CELL_CHANNELS:
            out[f"{prefix}_cell_{name}"] = np.zeros(0) if data is None else np.asarray(data)
            out[f"{prefix}_cellnone_{name}"] = np.asarray([data is None])
        else:
            K, D = map_table(data)
            out[f"{prefix}_keys_{name}"] = K
            out[f"{prefix}_digest_{name}"] = D
        if name in EXPLICIT_MAPS:
            vals = [float(data[k]) for k in data]
            out[f"{prefix}_values_{name}"] = np.asarray(vals, dtype=float)
        elif (
            name == "gap_prev"
        ):  # the onset observations' face (remapped by a rebuild: the round trip)
            vals = [float(getattr(data[k], "face", np.nan)) for k in data]
            out[f"{prefix}_values_{name}"] = np.asarray(vals, dtype=float)
    for name, value in snapshot["plain"].items():
        out[f"{prefix}_plain_{name}"] = digest(value)
    return out


# ----------------------------------------------------------- frozen inputs
class NativeObject:
    """A native object or local closure dropped from a frozen pickle."""

    __slots__ = ("typename",)

    def __init__(self, typename: str) -> None:
        self.typename = typename

    def __reduce__(self) -> "tuple[type[NativeObject],tuple[str]]":
        return (NativeObject, (self.typename,))


# Use the capture module's stable serialization identity for native
# placeholders.
NativeObject.__module__ = "imppy.contact.capture"


def _droppable(obj: object) -> str | None:
    if type(type(obj)).__name__ == "pybind11_type":
        return "native " + type(obj).__qualname__
    if isinstance(obj, types.FunctionType) and "<locals>" in obj.__qualname__:
        return "closure " + obj.__qualname__
    if isinstance(obj, types.BuiltinFunctionType) and "_cpp" in str(
        getattr(obj, "__module__", "") or ""
    ):
        return "native function " + obj.__name__
    return None


_Reduction = tuple[type[NativeObject], tuple[str]] | types.NotImplementedType


class _FrozenPickler(pickle.Pickler):
    def __init__(self, f: BinaryIO) -> None:
        super().__init__(f, protocol=pickle.HIGHEST_PROTOCOL)
        self.dropped: set[str] = set()

    def reducer_override(self, obj: object) -> _Reduction:
        what = _droppable(obj)
        if what is None:
            # Delegate ordinary objects to the standard pickle reducer.
            fallback: _Reduction = NotImplemented
            return fallback
        self.dropped.add(what)
        return (NativeObject, (what,))


def freeze(obj: object) -> tuple[bytes, list[str]]:
    """Return (pickle bytes, sorted dropped object kinds), reading only."""
    buf = io.BytesIO()
    p = _FrozenPickler(buf)
    p.dump(obj)
    return buf.getvalue(), sorted(p.dropped)


def _array_objects(value: object) -> Iterator[object]:
    """Yield object references from numeric-record fields without copying.

    Recurse through the finite dtype structure, not the object graph.
    Temporary field views never enter the graph's identity set, where
    reused view IDs could otherwise hide an unrelated object.
    """
    if isinstance(value, (np.ndarray, np.void)) and value.dtype.names:
        fields = value.dtype.fields
        if fields is None:
            raise ValueError("capture: named dtype without field descriptors")
        for name in value.dtype.names:
            if fields[name][0].hasobject:
                yield from _array_objects(value[name])
    elif isinstance(value, np.ndarray):
        yield from value.flat
    else:
        yield value


def _contains_native(v: object, seen: set[int] | None = None) -> bool:
    """Look for dropped objects in the stored state of a frozen input."""
    seen = set() if seen is None else seen
    stack = [v]
    while stack:
        x = stack.pop()
        if isinstance(x, NativeObject):
            return True
        # Pickle resolves global functions and classes by name. Their live
        # attributes and module globals are outside the frozen graph.
        if x is None or isinstance(
            x, (bool, int, float, complex, str, bytes, type, types.FunctionType)
        ):
            continue
        if id(x) in seen:
            continue
        seen.add(id(x))
        if isinstance(x, (np.ndarray, np.void)):
            if x.dtype.hasobject:
                stack.extend(_array_objects(x))
            continue
        if isinstance(x, np.generic):
            continue
        if isinstance(x, (list, tuple, set, frozenset)):
            stack.extend(x)
            continue
        if isinstance(x, dict):
            stack.extend(x.keys())
            stack.extend(x.values())
            continue
        for cls in type(x).__mro__:
            # Actual slot descriptors also cover string declarations,
            # private name mangling and shadowed slots in an inheritance
            # chain.
            for descriptor in vars(cls).values():
                if (
                    isinstance(descriptor, types.GetSetDescriptorType)
                    and descriptor.__name__ == "__dict__"
                ):
                    stack.extend(descriptor.__get__(x, type(x)).values())
                elif isinstance(descriptor, types.MemberDescriptorType):
                    try:
                        stack.append(descriptor.__get__(x, type(x)))
                    except AttributeError:  # an uninitialized slot
                        pass
    return False


def purge_native(topo: "ContactTopology") -> list[str]:
    """Drop lazily rebuilt caches holding dropped objects; return names.

    A dropped object anywhere else is an error (the replay would read it).
    """
    purged = []
    static = topo.fast_static[0] if topo.fast_static else None
    if isinstance(static, dict):
        for key in [k for k, v in static.items() if _contains_native(v)]:
            del static[key]
            purged.append("fast_static." + str(key))
    for feature_key in [k for k, v in topo.feature_cache.items() if _contains_native(v)]:
        del topo.feature_cache[feature_key]
        purged.append("feature_cache." + str(feature_key))
    if topo.reference_checks and _contains_native(topo.reference_checks[0]):
        topo.reference_checks[0] = None
        purged.append("reference_checks")
    for f in _fields(topo):
        if _contains_native(getattr(topo, f.name)):
            raise ValueError(
                f"capture: a dropped native object in topo.{f.name} (not a rebuilt cache)"
            )
    return purged


def check_no_native(*objects: object) -> None:
    """Raise ValueError if frozen cfg / setup carry a dropped object."""
    for k, obj in enumerate(objects):
        if _contains_native(obj):
            raise ValueError(f"capture: a dropped native object in the frozen input {int(k)}")


def thaw(blob: bytes) -> object:
    """Restore a trusted local snapshot made by freeze.

    Pickles can execute code. Never pass bytes from an untrusted source.
    Normal inspection reads the numeric arrays with allow_pickle=False.
    """
    payload = gzip.decompress(blob) if blob[:2] == b"\x1f\x8b" else blob
    return pickle.loads(payload)  # nosec B301


# ---------------------------------------------------------- plain topology
def padded(rows: Iterable[Iterable[int]] | None, width: int | None = None) -> npt.NDArray[np.int64]:
    values = [] if rows is None else [list(map(int, r)) for r in rows]
    width = max([len(r) for r in values] + [width or 0, 1])
    return np.asarray([r + [-1] * (width - len(r)) for r in values], dtype=np.int64).reshape(
        -1, width
    )


def _csr(rows: list[npt.NDArray[np.int64]]) -> tuple[npt.NDArray[np.int64], ...]:
    rows = [np.asarray(r, dtype=np.int64).ravel() for r in rows]
    off = np.r_[0, np.cumsum([len(r) for r in rows])].astype(np.int64)
    flat = np.concatenate(rows).astype(np.int64) if rows else np.zeros(0, np.int64)
    return off, flat


def topology_arrays(topo: "ContactTopology", setup: "ContactSetup") -> dict[str, npt.NDArray[Any]]:
    """Return the evaluation's plain topology, building no cache."""
    from imppy.contact.membership import cell_reference_scales

    out: dict[str, npt.NDArray[Any]] = {}
    adj = topo.adjacency
    if adj is not None:
        out["cells_vertices"] = padded(adj.el_verts, 8)
        out["cells_nvert"] = np.asarray([len(r) for r in adj.el_verts], dtype=np.int64)
        out["cells_body"] = np.asarray(adj.el_body, dtype=np.int64)
    ordered = topo.master_el_verts_ord[0]
    out["plate_faces"] = padded(ordered if ordered is not None else topo.master_el_verts, 4)
    out["plate_face_owner"] = np.asarray(
        topo.owner_el_plate[0] if topo.owner_el_plate[0] is not None else [], dtype=np.int64
    )
    if topo.owner_plate[0] is not None:
        idx, _ptr, cnt = topo.owner_plate[0]
        out["plate_owner_idx"], out["plate_owner_cnt"] = (
            np.asarray(idx, np.int64),
            np.asarray(cnt, np.int64),
        )
    out["bullet_faces"] = padded(topo.bullet_master_el_verts, 4)
    if topo.owner_el_bullet[0] is not None:
        out["bullet_face_owner"] = np.asarray(topo.owner_el_bullet[0], dtype=np.int64)
    if topo.owner_bullet[0] is not None:
        idx, _ptr, cnt = topo.owner_bullet[0]
        out["bullet_owner_idx"], out["bullet_owner_cnt"] = (
            np.asarray(idx, np.int64),
            np.asarray(cnt, np.int64),
        )
    for body, name in ((0, "plate"), (1, "bullet")):
        physical = topo.feature_surfaces[body]
        selected = ordered if body == 0 else topo.bullet_master_el_verts
        source = selected if physical is None else physical  # features.feature_binding's own rule
        out["sigma_" + name] = padded(source if source is not None else [], 4)
        owners = topo.feature_owners[body] if physical is not None else None
        out[f"sigma_{name}_owner"] = np.asarray([] if owners is None else owners, dtype=np.int64)
    ring = topo.master_ring_ordered[0]
    if ring is not None:
        out["plate_ring_offsets"], out["plate_ring_faces"] = _csr(ring)
    out["slave_nodes"] = np.asarray(sorted(int(v) for v in topo.slave_nodes), dtype=np.int64)
    out["plate_slave_nodes"] = np.asarray(
        sorted(int(v) for v in topo.plate_slave_nodes), dtype=np.int64
    )
    if topo.reverse_cells is not None:
        ids, vertices, nvert = topo.reverse_cells
        out["reverse_cell_ids"] = np.asarray(ids, dtype=np.int64)
        out["reverse_cell_vertices"] = np.asarray(vertices, dtype=np.int64)
        out["reverse_cell_nvert"] = np.asarray(nvert, dtype=np.int64)
        out["reverse_cell_scales"] = np.asarray(
            cell_reference_scales(setup.ref_coords, vertices, nvert), dtype=float
        )
    events = getattr(topo, "surface_events", None) or {}
    out["surface_event_names"] = np.asarray(sorted(events), dtype=str)
    out["surface_event_values"] = np.asarray(
        [float(events[k]) if np.ndim(events[k]) == 0 else np.nan for k in sorted(events)],
        dtype=float,
    )
    return out


# ------------------------------------------------------------- the witness
def face_bounds(
    loop: npt.NDArray[np.int64],
    x_all: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
    kernels: "ContactKernels",
) -> tuple[float, float, float, float, bool]:
    """Return one face's witness (d2, U2, L, atol, certified).

    The certificate is the selected bundle's (kernels.certify_global), as
    face_closest_eval: a production run's C++ lane certifies with no BLAS
    reduction, the same bits on every OpenBLAS kernel.
    """
    vertices = [int(v) for v in loop if int(v) >= 0]
    pts = np.asarray(x_all, dtype=float)[np.asarray(vertices, dtype=np.int64)]
    x = np.asarray(x, dtype=float)
    eps64 = 64.0 * np.finfo(float).eps
    allow = eps64 * max(float(np.max(np.abs(pts))), float(np.max(np.abs(x))))
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    box2 = sum(
        max(float(lo[k]) - float(x[k]), float(x[k]) - float(hi[k]), 0.0) ** 2 for k in range(3)
    )
    normal = kernels.polygon_normal_newell(pts)
    d2 = float(kernels.face_closest_eval(vertices, pts, normal, x, assume_ordered=True)[6])
    U2, bound2, atol, certified = d2, None, np.nan, False
    if np.isfinite(d2):
        U_c, bound2, atol = surface_reference.face_certificate(
            pts, x, d2, kernels
        )  # surface_bounds' own per-face statement
        if U_c is not None:
            certified = True
            U2 = min(U2, U_c)
    if bound2 is None:
        bound2 = box2
    return d2, U2, max(math.sqrt(bound2) - allow, 0.0), atol, certified


def _sign(nv: int, Xr: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    from imppy.fem.validity import hex_ref, tet_ref, wedge_ref

    return (hex_ref if nv == 8 else wedge_ref if nv == 6 else tet_ref)(Xr)


def cell_verdicts(
    vertices: npt.ArrayLike,
    nvert: npt.ArrayLike,
    ref: npt.ArrayLike,
    x: npt.ArrayLike,
    kernels: "ContactKernels",
) -> npt.NDArray[np.int64]:
    """Recompute cell validity (1/-1/0/2/3), not engine bit identity.

    The capture arrays do not store engine adjacency-cell reference scales.
    Reconstructing them here supports a diagnostic geometry oracle, but
    cannot certify agreement with another build's original normalization
    arithmetic.
    """
    vertices, nvert = np.asarray(vertices, dtype=np.int64), np.asarray(nvert, dtype=np.int64)
    out = np.zeros(len(nvert), dtype=np.int64)
    for nv in (8, 6, 4):
        rows = np.flatnonzero(nvert == nv)
        if not rows.size:
            continue
        verts = vertices[rows, :nv]
        sign = _sign(nv, np.asarray(ref, dtype=float)[verts])
        f = (
            kernels.hex_validity
            if nv == 8
            else kernels.wedge_validity
            if nv == 6
            else kernels.tet_validity
        )
        v, _ = f(np.asarray(x, dtype=float)[verts], sign)
        from imppy.contact.membership import complete_cell_certificate

        for row in np.flatnonzero(v == 0):
            v[row] = complete_cell_certificate(np.asarray(x, dtype=float)[verts[row]], sign[row])
        out[rows] = np.asarray(v, dtype=np.int64)
    other = np.flatnonzero(~np.isin(nvert, (8, 6, 4)))
    out[other] = 0
    return out


def _owner_rows(idx: npt.NDArray[np.int64], cnt: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    off = np.r_[0, np.cumsum(cnt)].astype(np.int64)
    width = int(max(cnt.max(initial=0), 1))
    rows = np.full((len(cnt), width), -1, dtype=np.int64)
    for f in range(len(cnt)):
        rows[f, : cnt[f]] = idx[off[f] : off[f + 1]]
    return rows


def _eroded(
    faces: npt.NDArray[np.int64],
    face_activity: npt.NDArray[np.float64] | None,
    node_activity: npt.NDArray[np.float64] | None,
    threshold: float,
) -> npt.NDArray[np.bool_]:
    """Return the eroded-face mask by nts.fast_rev_precompute's rule."""
    if face_activity is not None and len(face_activity):
        return np.asarray(face_activity, dtype=float) < threshold
    if node_activity is None or not len(node_activity):
        return np.zeros(len(faces), dtype=bool)
    act = np.asarray(node_activity, dtype=float)
    return np.asarray([bool(np.any(act[r[r >= 0]] < threshold)) for r in faces], dtype=bool)


def pure_masked(
    faces: npt.ArrayLike,
    owner_idx: npt.ArrayLike,
    owner_cnt: npt.ArrayLike,
    face_activity: npt.NDArray[np.float64] | None,
    node_activity: npt.NDArray[np.float64] | None,
    threshold: float,
    ref: npt.NDArray[np.float64],
    x: npt.ArrayLike,
    quad_eps: float,
    kernels: "ContactKernels",
) -> npt.NDArray[np.int64]:
    """Return sorted live faces whose owner or face is not certified."""
    faces = np.asarray(faces, dtype=np.int64)
    rows = _owner_rows(np.asarray(owner_idx, dtype=np.int64), np.asarray(owner_cnt, dtype=np.int64))
    keys: dict[tuple[int, ...], int] = {}
    owner_of = np.empty(len(rows), dtype=np.int64)
    for f, r in enumerate(rows):
        owner_of[f] = keys.setdefault(tuple(r[r >= 0]), len(keys))
    uniq = list(keys)
    width = max((len(u) for u in uniq), default=1)
    verts = np.asarray([list(u) + [-1] * (width - len(u)) for u in uniq], dtype=np.int64).reshape(
        -1, width
    )
    verdict = cell_verdicts(
        verts, np.asarray([len(u) for u in uniq], dtype=np.int64), ref, x, kernels
    )
    from imppy.contact.membership import contact_cell_positive

    bad = np.logical_not(contact_cell_positive(verdict[owner_of]))
    width = np.sum(faces >= 0, axis=1)
    quad = np.flatnonzero(width == 4)
    if quad.size:
        vq = np.asarray(
            kernels.quad_face_validity(np.asarray(x, dtype=float)[faces[quad]], quad_eps)
        )
        bad[quad[vq != 1]] = True
    tri = np.flatnonzero(width == 3)
    if tri.size:
        vt = np.asarray(
            kernels.triangle_face_validity(np.asarray(x, dtype=float)[faces[tri][:, :3]], quad_eps)
        )
        bad[tri[vt != 1]] = True
    live = ~_eroded(faces, face_activity, node_activity, threshold)
    return np.flatnonzero(bad & live).astype(np.int64)


def _box_d2(
    cells_vertices: npt.ArrayLike, x_all: npt.ArrayLike, x: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return each cell's squared box distance from x, (p0 + p2) + p1."""
    V = np.asarray(cells_vertices, dtype=np.int64)
    X = np.asarray(x_all, dtype=float)
    P = X[np.where(V >= 0, V, V.max(axis=1, keepdims=True))]
    lo, hi = P.min(axis=1), P.max(axis=1)
    d = np.maximum(np.maximum(lo - x, x - hi), 0.0)
    p: npt.NDArray[np.float64] = d * d
    return (p[:, 0] + p[:, 2]) + p[:, 1]


def _box_meets(
    cells_vertices: npt.NDArray[np.int64],
    x_all: npt.ArrayLike,
    x: npt.NDArray[np.float64],
    r2: float,
) -> npt.NDArray[np.int64]:
    """Return the cells whose vertex box meets the ball B(x, sqrt(r2))."""
    X = np.asarray(x_all, dtype=float)
    d2 = _box_d2(cells_vertices, X, x)
    r = math.sqrt(r2) + 64.0 * np.finfo(float).eps * max(
        float(np.max(np.abs(X))), float(np.max(np.abs(x)))
    )
    return np.flatnonzero(d2 <= r * r * (1.0 + 64.0 * np.finfo(float).eps))


def _forward_witness_geometry(
    d: dict[str, npt.NDArray[Any]], kernels: "ContactKernels", parameters: dict[str, float]
) -> tuple[npt.NDArray[np.float64], ...]:
    """Prepare the unchanged master surface once for an evaluation."""
    from imppy.contact.search import forward_search_radius

    faces, x_all = d["plate_faces"], d["x"]
    off, flat = _csr([r[r >= 0] for r in faces])
    # the screen's own predicate with the active / validity filter removed
    # (search.screen_forward_candidates) on the forward owner geometry's
    # centers / normals / edges (no activity: nothing eroded; bounds feed
    # the footprint diagnostic only)
    geometry = kernels.forward_owner_geometry(
        x_all,
        off,
        flat,
        *(_csr_owner(d)),
        None,
        None,
        0.0,
        np.asarray([x_all.min(axis=0), x_all.max(axis=0)]),
        float(parameters["dip_factor_fwd"]),
        float(parameters["h_contact"]),
    )
    mc, mn, me = geometry[0], geometry[1], geometry[2]
    thr = forward_search_radius(
        me, float(parameters["dip_factor_fwd"]), float(parameters["h_contact"])
    )
    return mc, mn, thr


def _witness_solve_set(
    d: dict[str, npt.NDArray[Any]],
    node: int,
    body: int,
    kernels: "ContactKernels",
    parameters: dict[str, float],
    forward_geometry: tuple[npt.NDArray[np.float64], ...] | None,
) -> tuple[npt.NDArray[np.int64], int | None, int | None, float | None]:
    """Collect screened, tracked, retained, selected faces for one node."""
    x_all = d["x"]
    faces = d["plate_faces"] if body == 0 else d["bullet_faces"]
    tracked = None
    solve: set[int] = set()
    if body == 0 and len(faces):
        mc, mn, thr = (
            forward_geometry
            if forward_geometry is not None
            else _forward_witness_geometry(d, kernels, parameters)
        )
        empty = np.zeros(0, dtype=np.int64)
        _, s_off, s_cand = kernels.screen_forward_candidates(
            np.asarray([node], dtype=np.int64),
            x_all,
            mc,
            mn,
            thr,
            np.ones(len(faces), dtype=bool),
            empty,
            empty,
        )
        solve.update(int(f) for f in np.asarray(s_cand)[int(s_off[0]) : int(s_off[1])])
        t = (
            int(d["pre_cell_last_master_face"][node])
            if len(d["pre_cell_last_master_face"]) > node
            else -1
        )
        if 0 <= t < len(faces) and "plate_ring_offsets" in d:
            ro, rf = d["plate_ring_offsets"], d["plate_ring_faces"]
            solve.update(int(f) for f in rf[ro[t] : ro[t + 1]])
        tracked = t
    custody = _explicit(d, "pre", "engage.face", node)
    if custody is not None and 0 <= int(custody) < len(faces):
        solve.add(int(custody))
    winner, d2_e = _winner(d, node) if body == 0 else _reverse_winner(d, node)
    if winner is not None and 0 <= winner < len(faces):
        solve.add(int(winner))
    F = np.asarray(sorted(solve), dtype=np.int64)
    return F, tracked, winner, d2_e


def _winner_counts(
    F: npt.NDArray[np.int64], rows: npt.NDArray[np.float64], winner: int | None, d2_e: float | None
) -> npt.NDArray[np.int64]:
    """Compare the selected distance with independently rebuilt bounds."""
    hard = not_global = nearer = bitwise = 0
    if winner is not None and d2_e is not None and winner in set(F.tolist()):
        from imppy.contact import geometry as _cg

        k = int(np.searchsorted(F, winner))
        dw, U2w, Lw, atolw, _ = rows[k]
        hard = int(d2_e < Lw * Lw)
        not_global = int(
            d2_e - U2w > _cg._CP_CERT_RTOL * U2w + (0.0 if not np.isfinite(atolw) else atolw)
        )
        bitwise = int(dw == d2_e)
        nearer = int(
            sum(
                1
                for j, f in enumerate(F)
                if f != winner
                and rows[j, 1] * (1.0 + _cg._CP_CERT_RTOL)
                + (0.0 if not np.isfinite(rows[j, 3]) else rows[j, 3])
                < d2_e
            )
        )
    # Identity self-check on every solved face, d2_f >= L_f^2 (the
    # certificate is seeded with U = d2_f and L <= U (1 - rtol) - atol
    # < d2_f; the box fallback's box2 <= d2_f -- it cannot fire on finite
    # data; a nonzero count is a broken implementation). The discriminating
    # line is 'hard' on the winners whose witness d2 is not the engine's
    # bitwise (where it is, 'hard' is tautological too)
    unsound = int(sum(1 for row in rows if np.isfinite(row[0]) and row[0] < row[2] * row[2]))
    return np.asarray([hard, not_global, bitwise, nearer, unsound], dtype=np.int64)


def node_witness(
    d: dict[str, npt.NDArray[Any]],
    node: int,
    body: int,
    kernels: "ContactKernels",
    parameters: dict[str, float],
    *,
    forward_geometry: tuple[npt.NDArray[np.float64], ...] | None = None,
) -> dict[str, npt.NDArray[Any]]:
    """Return a listed node's witness against `body` (0 plate, 1 bullet).

    Returns a dict of arrays (keys prefixed by the caller).
    """
    x_all, ref = d["x"], d["ref"]
    x = np.asarray(x_all[node], dtype=float)
    faces = d["plate_faces"] if body == 0 else d["bullet_faces"]
    out = {}
    F, tracked, winner, d2_e = _witness_solve_set(
        d, node, body, kernels, parameters, forward_geometry
    )
    if tracked is not None:
        out["tracked"] = np.asarray([tracked])
    rows = [face_bounds(faces[f], x_all, x, kernels) for f in F]
    out["solve_faces"] = F
    out["solve_vertices"] = faces[F] if len(F) else np.zeros((0, faces.shape[1]), np.int64)
    out["solve"] = np.asarray(rows, dtype=float).reshape(-1, 5)  # d2, U2, L, atol, certified
    if (
        body == 0
        and "tracked" in out
        and out["tracked"][0] >= 0
        and len(d["pre_cell_last_master_xieta"]) > node
    ):
        t = int(out["tracked"][0])
        loop = [int(v) for v in faces[t] if v >= 0]
        pts = x_all[np.asarray(loop, dtype=np.int64)]
        xi0 = np.asarray(d["pre_cell_last_master_xieta"][node], dtype=float)
        out["tracked_d2"] = np.asarray(
            [
                float(
                    kernels.face_closest_eval(
                        loop,
                        pts,
                        kernels.polygon_normal_newell(pts),
                        x,
                        xi_eta0=xi0,
                        assume_ordered=True,
                    )[6]
                )
            ]
        )
    out["winner"] = np.asarray(
        [-1 if winner is None else winner, np.nan if d2_e is None else d2_e], dtype=float
    )
    out["counts"] = _winner_counts(F, out["solve"], winner, d2_e)
    # U_k = sqrt(U2) of surface_bounds over the body's Sigma, its cap the
    # solve set's best FINITE U2 (a pruning cap only: every solved face is
    # a Sigma face); an empty or non-finite solve set gives no cap and no
    # ball (flags): never a sweep of every Sigma face projecting faces the
    # engine never projects; a non-finite projection inside surface_bounds
    # is flagged, not raised
    finite = out["solve"][np.isfinite(out["solve"][:, 1]), 1] if len(F) else np.zeros(0)
    nonfinite = int(len(F) - len(finite))
    sigma = d["sigma_plate"] if body == 0 else d["sigma_bullet"]
    U2k, L, n_unv, n_box, sigma_failed = np.nan, np.nan, 0, 0, 0
    if len(finite):
        try:
            U2, L, n_unv, n_box, *_ = surface_reference.surface_bounds(
                [tuple(int(v) for v in r if v >= 0) for r in sigma],
                x_all,
                x,
                float(np.min(finite)),
                kernels=kernels,
            )
            U2k = float(U2) if np.isfinite(U2) else float(np.min(finite))
        except ValueError:
            sigma_failed = 1
    out["sigma"] = np.asarray([U2k, L, n_unv, n_box], dtype=float)
    adjacency = "cells_vertices" in d
    out["flags"] = np.asarray(
        [int(len(F) == 0), nonfinite, sigma_failed, int(not adjacency)], dtype=np.int64
    )
    owners = (
        d["plate_face_owner"] if body == 0 else d.get("bullet_face_owner", np.zeros(0, np.int64))
    )
    cells = set(int(owners[f]) for f in F if f < len(owners))
    if adjacency and np.isfinite(U2k):
        body_rows = np.flatnonzero(d["cells_body"] == body)
        hit = _box_meets(d["cells_vertices"][body_rows], x_all, x, U2k)
        cells.update(int(c) for c in body_rows[hit])
    Dk = np.asarray(sorted(cells), dtype=np.int64)
    out["dk_cells"] = Dk
    if adjacency and len(Dk):
        out["dk_verdict"] = cell_verdicts(
            d["cells_vertices"][Dk], d["cells_nvert"][Dk], ref, x_all, kernels
        )
        out["dk_activity"] = (
            np.asarray(d["cell_activity"], dtype=float)[Dk]
            if len(d["cell_activity"])
            else np.ones(len(Dk))
        )
    else:  # not computed (no adjacency): -9, never read as a verdict
        out["dk_verdict"] = np.full(len(Dk), -9, dtype=np.int64)
        out["dk_activity"] = np.full(len(Dk), np.nan)
    return out


def _csr_owner(d: dict[str, npt.NDArray[Any]]) -> tuple[npt.NDArray[np.int64], ...]:
    idx, cnt = d["plate_owner_idx"], d["plate_owner_cnt"]
    return np.r_[0, np.cumsum(cnt)].astype(np.int64), np.asarray(idx, dtype=np.int64)


def _explicit(d: dict[str, npt.NDArray[Any]], prefix: str, name: str, node: int) -> float | None:
    K = d.get(f"{prefix}_keys_{name}")
    V = d.get(f"{prefix}_values_{name}")
    if K is None or V is None or not len(K):
        return None
    hit = np.flatnonzero(K[:, 0] == int(node))
    return None if not hit.size or not np.isfinite(V[hit[0]]) else float(V[hit[0]])


def _reverse_winner(
    d: dict[str, npt.NDArray[Any]], node: int
) -> tuple[int, float] | tuple[None, None]:
    """Return the node's reverse selection (bullet face, d2) from 'sel'."""
    sel = np.asarray(d.get("rec_sel", np.zeros((0, WIDTH["sel"]))), dtype=float).reshape(
        -1, WIDTH["sel"]
    )
    rows = sel[sel[:, 0] == float(node)]
    if not len(rows) or rows[-1, 1] < 0:
        return None, None
    return int(rows[-1, 1]), float(rows[-1, 2])


def _winner(d: dict[str, npt.NDArray[Any]], node: int) -> tuple[int, float] | tuple[None, None]:
    fs = np.asarray(d.get("rec_fselect", np.zeros((0, WIDTH["fselect"]))), dtype=float).reshape(
        -1, WIDTH["fselect"]
    )
    rows = fs[(fs[:, 1] == float(node)) & ((fs[:, 3].astype(np.int64) & FW_CAPTURED) != 0)]
    if not len(rows) or rows[-1, FSELECT_FACE] < 0:
        return None, None
    return int(rows[-1, FSELECT_FACE]), float(rows[-1, FSELECT_D2])


PARAMETERS = ("dip_factor_fwd", "h_contact", "activity_threshold", "quad_degeneracy_eps", "h_min")


def witness_parameters(d: dict[str, npt.NDArray[Any]]) -> dict[str, float]:
    """Read the dump's scalars in CaptureObserver._capture_post's order."""
    return dict(zip(PARAMETERS, (float(v) for v in d["parameters"])))


def witness(
    d: dict[str, npt.NDArray[Any]], kernels: "ContactKernels", parameters: dict[str, float]
) -> dict[str, npt.NDArray[Any]]:
    """Return every listed node's witness and both passes' masked sets."""
    out = {}
    forward_geometry = None
    for k, node in enumerate(np.asarray(d["nodes"], dtype=np.int64)):
        body = int(d["nodes_pass"][k])
        if body < 0:
            continue
        if body == 0 and len(d["plate_faces"]) and forward_geometry is None:
            forward_geometry = _forward_witness_geometry(d, kernels, parameters)
        for key, value in node_witness(
            d, int(node), body, kernels, parameters, forward_geometry=forward_geometry
        ).items():
            out[f"w{int(k)}_{key}"] = value
    thr = float(parameters["activity_threshold"])
    for name, body, faces, idx, cnt, fa in (
        ("forward", 0, "plate_faces", "plate_owner_idx", "plate_owner_cnt", "plate_face_activity"),
        (
            "reverse",
            1,
            "bullet_faces",
            "bullet_owner_idx",
            "bullet_owner_cnt",
            "bullet_face_activity",
        ),
    ):
        if not bool(d["pass_physical"][body]) or idx not in d or not len(d[faces]):
            continue
        out["masked_pure_" + name] = pure_masked(
            d[faces],
            d[idx],
            d[cnt],
            d.get(fa),
            d.get("active_node_mask"),
            thr,
            d["ref"],
            d["x"],
            float(parameters["quad_degeneracy_eps"]),
            kernels,
        )
    return out


def searchable(d: Mapping[str, npt.NDArray[Any]], node: int, threshold: float) -> int:
    """Evaluate select_forward_tracked's query predicate on the dump."""
    if not np.isin(node, d["slave_nodes"]):
        return -1
    act = d.get("active_node_mask")
    if act is not None and len(act) and node < len(act) and act[node] < threshold:
        return 0
    env = d.get("envelope")
    x = d["x"][node]
    in_box = env is not None and len(env) and not (np.any(x < env[0]) or np.any(x > env[1]))
    tracker = d["pre_cell_last_master_face"]
    held = bool(np.isin(node, d.get("history_nodes", np.zeros(0, np.int64)))) or (
        node < len(tracker) and 0 <= int(tracker[node]) < len(d["plate_faces"])
    )
    return int(bool(in_box) or held)


# --------------------------------------------------------------- the files
def frozen_name(directory: str, sha: str) -> str:
    return os.path.join(directory, f"capture_frozen_{sha[:16]}.pkl.gz")


def write_frozen(directory: str, blob: bytes) -> tuple[str, ...]:
    """Write the content-addressed blob once; return (name, sha256).

    The pickle preserves absolute paths/provenance. Its hash proves exact
    raw bytes, not portable logical-input equality across checkouts. No
    reader may substitute that unsupported stronger interpretation.
    """
    sha = hashlib.sha256(blob).hexdigest()
    name = frozen_name(directory, sha)
    if not os.path.exists(name):
        tmp = os.path.join(directory, ".tmp_" + os.path.basename(name))
        try:
            with open(tmp, "wb") as fh:
                fh.write(gzip.compress(blob, compresslevel=1))
            os.replace(tmp, name)
        except BaseException:
            # Cleanup must not hide a write failure or swallow an
            # interruption.
            with suppress(OSError):
                os.unlink(tmp)
            raise
    return name, sha


def dump_name(
    directory: str, step: int, consumed: int, rank: str, *, run_id: str | None = None
) -> str:
    # Keep old archive names readable. New sessions cannot overwrite
    # another session's identical step/ordinal in a reused output
    # directory.
    suffix = "" if run_id is None else "_run" + str(run_id)
    return os.path.join(
        directory, f"capture_{int(step):07d}_{int(consumed):07d}_rank{rank}{suffix}.npz"
    )


def write_dump(name: "str | Path", arrays: Mapping[str, npt.NDArray[Any]]) -> None:
    """Publish atomically; discard failed staging files when possible."""
    tmp = os.path.join(os.path.dirname(name), ".tmp_" + os.path.basename(name))
    try:
        np.savez_compressed(tmp, allow_pickle=False, **arrays)
        os.replace(tmp, name)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp)
        raise


def load_dump(name: "Path") -> dict[str, npt.NDArray[Any]]:
    with np.load(name, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
