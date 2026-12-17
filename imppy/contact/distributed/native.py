"""Configuration/field I/O for the native distributed contact controller.

The controller owns geometry, search, histories, communication and
accounting. This boundary binds existing configuration classes and
publishes completed physical-owner outputs to the nodal field. It is not an
alternative contact law.
"""

import copy
import importlib
import time
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.contact import ACTIVITY_FLOOR, geometry
from imppy.contact.distributed.entries import entry_faces, entry_metadata
from imppy.contact.distributed.features import feature_inputs as _feature_group
from imppy.contact.distributed.surface import COUNT_DIAGNOSTICS, ContactFace, OwnerDampingEndpoint
from imppy.contact.kernels import _CPP_MODULE
from imppy.contact.state import native_history, restore_contact_state
from imppy.fem.fields import as_array
from imppy.fem.validity import (
    hex_ref,
    hex_validity,
    quad_face_validity,
    tet_ref,
    tet_validity,
    triangle_face_validity,
    wedge_ref,
    wedge_validity,
)
from imppy.mpi import distributed as ds
from imppy.mpi.parallel import PhysicalVector

if TYPE_CHECKING:
    from typing import Protocol, TypedDict

    from mpi4py.MPI import Intracomm

    from imppy.config import Config
    from imppy.contact.distributed.entries import SlaveEntries
    from imppy.contact.distributed.solver import ContactPartition, DistributedContact
    from imppy.contact.distributed.surface import FeaturePartition
    from imppy.contact.distributed.volume import VolumeTable
    from imppy.contact.kernels import ContactKernels
    from imppy.contact.setup import ContactSetup
    from imppy.contact.state import ContactStepAccum, _NativeHistory
    from imppy.fem.fields import ArrayField, ArrayVector, NodalField
    from imppy.fem.partition import MeshPartition

    _FaceRecord = tuple[
        int,
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, ...],
        int,
        float,
        tuple[tuple[int, ...], ...],
        tuple[object, ...],
    ]
    _FeatureKey = tuple[
        tuple[tuple[int, ...], ...],
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, ...],
        dict[int, tuple[Any, ...]],
    ]
    _DomainSources = tuple[tuple[tuple[Any, ...], ...] | None, tuple[float, ...] | None]

    class _NodalDomain(TypedDict):
        cell_ids: npt.NDArray[np.int64]
        element_rows: npt.NDArray[np.int64]
        nvert: npt.NDArray[np.int64]
        vertices: npt.NDArray[np.int64]
        refs: npt.NDArray[np.float64]
        live: npt.NDArray[np.uint8]
        faces: list[_FaceRecord]
        selected: npt.NDArray[np.uint8]
        face_cells: npt.NDArray[np.int64]

    class NativeController(Protocol):
        """Native evaluation, rollback and lazy view access."""

        def fork(self) -> "NativeController": ...
        def joint_removal_endpoint(
            self, coordinates: npt.NDArray[np.float64], /
        ) -> "NativeController": ...
        def view_records(self) -> dict[str, Any]: ...
        @property
        def metrics(self) -> dict[str, Any]: ...
        @property
        def metric_counters(self) -> dict[str, Any]: ...
        def evaluate(
            self,
            history: _NativeHistory | None,
            parameters: dict[str, object],
            displacement: npt.NDArray[np.float64],
            velocity: npt.NDArray[np.float64],
            mass: npt.NDArray[np.float64],
            activity: npt.NDArray[np.float64] | None,
            /,
        ) -> dict[str, Any]: ...


# Bounded identity cache. Keep the faces alive with their records.
_FACE_RECORDS: dict[int, tuple[tuple[ContactFace, ...], list["_FaceRecord"]]] = {}
_FACE_RECORD_ENTRIES = 8
_LENDING_RELEASE: list[
    ModuleType
] = []  # the extension whose node lending window is released at interpreter exit


def _register_lending_release(extension: ModuleType) -> None:
    """Register the node lending window's release before MPI finalizes.

    Every rank constructs its lending controller in lockstep, so every rank
    registers this handler; Python runs it at exit before mpi4py's
    finalization. A process that never reaches a normal exit (an abort)
    leaves the window to MPI. Registered once per process.
    """
    if _LENDING_RELEASE:
        return
    import atexit

    _LENDING_RELEASE.append(extension)
    atexit.register(extension.release_node_lending)


def setup_lending_window(cfg: "Config", comm: "Intracomm") -> ModuleType:
    """Create the node lending window at setup; return the extension.

    The window is the same setup-time collective of every rank that the
    native contact controller's construction makes at its first evaluation
    (NativeContactBoundary.build); made here first, it is reused there (the
    communicator, the reply team and the constitutive window are checked),
    its calls enter the communication record here, and its local refusal
    joins that construction's agreement before use (until then a refused
    window neither lends nor binds).
    """
    extension = importlib.import_module(_CPP_MODULE)
    before = dict(extension.node_lending_setup_calls())
    extension.setup_node_lending(comm.py2f(), int(cfg.parallel.contact_reply_threads), True)
    for key, count in extension.node_lending_setup_calls().items():
        ds.COMMUNICATION.mpi[key] += count - before.get(key, 0)
    _register_lending_release(extension)
    return extension


def face_records(
    faces: tuple[ContactFace, ...],
) -> list["_FaceRecord"]:
    """Return face records with bounded LRU reuse of tuple identities."""
    cached = _FACE_RECORDS.get(id(faces))
    if cached is not None and cached[0] is faces:
        del _FACE_RECORDS[id(faces)]
        _FACE_RECORDS[id(faces)] = cached
        return cached[1]
    names = tuple(f.name for f in fields(faces[0])) if faces else ()
    records = [tuple(getattr(face, name) for name in names) for face in faces]
    if len(_FACE_RECORDS) >= _FACE_RECORD_ENTRIES:
        del _FACE_RECORDS[next(iter(_FACE_RECORDS))]
    _FACE_RECORDS[id(faces)] = (faces, records)
    return records


def slave_entry_arrays(
    entries: "SlaveEntries | None", slaves: npt.NDArray[np.int64]
) -> dict[str, npt.NDArray[Any]]:
    """Return the slave entry tables as the native CSR, in `slaves` order.

    No table (None): the inputs carry none and the native pair site refuses
    birth. A table without an entry list for an assigned slave is a carrier
    fault, never an empty measure; the caller agrees the failure.
    """
    if entries is None:
        return {}
    missing = [int(g) for g in slaves if int(g) not in entries]
    if missing:
        raise ValueError(
            f"contact entry table carries no entry list for {len(missing)} assigned slaves "
            f"(first {missing[:4]}): the entries travel with every slave measure"
        )
    normals: list[float]
    offsets, shares, normals, oriented = [0], [], [], []
    face_of: dict[tuple[int, ...], int]
    vertices: list[int]
    face_of, loop_offsets, vertices, faces, signs = {}, [0], [], [], []
    for g in slaves:
        for (share, normal), face in zip(entries[int(g)], entry_faces(entries, int(g))):
            shares.append(float(share))
            normals.extend((0.0, 0.0, 0.0) if normal is None else (float(x) for x in normal))
            oriented.append(normal is not None)
            if face is None:
                faces.append(-1)
                signs.append(1)
            else:
                key = face.vertices
                if key not in face_of:
                    face_of[key] = len(face_of)
                    vertices.extend(key)
                    loop_offsets.append(len(vertices))
                faces.append(face_of[key])
                signs.append(face.sign)
        offsets.append(len(shares))
    metadata = entry_metadata(entries)
    nodes = sorted(metadata)
    return dict(
        slave_entry_offsets=np.asarray(offsets, dtype=np.int64),
        slave_entry_shares=np.asarray(shares),
        slave_entry_normals=np.asarray(normals, dtype=float),
        slave_entry_oriented=np.asarray(oriented, dtype=np.uint8),
        slave_entry_faces=np.asarray(faces, dtype=np.int64),
        slave_entry_signs=np.asarray(signs, dtype=np.int8),
        slave_loop_offsets=np.asarray(loop_offsets, dtype=np.int64),
        slave_loop_vertices=np.asarray(vertices, dtype=np.int64),
        slave_support_nodes=np.asarray(nodes, dtype=np.int64),
        slave_support_hosts=np.asarray([metadata[g][0] for g in nodes], dtype=np.int64),
        slave_support_reference=np.asarray([metadata[g][1] for g in nodes], dtype=float).reshape(
            -1, 3
        ),
    )


def nodal_domain_inputs(runtime: "DistributedContact") -> "_NodalDomain":
    """Return the generation-local complete owned material domain."""
    part = runtime.part
    from imppy.contact.distributed.volume import master_boundary

    cells = part.master_cells
    if runtime.surface is None:
        boundary, activity = master_boundary(cells), (1.0,) * len(cells)
    else:
        boundary, activity = runtime.surface.master_boundary, runtime.surface.master_activity
    local = runtime.local_of
    element = {int(g): i for i, g in enumerate(part.mesh.element_ids)}
    cell_of = {cell.number: i for i, cell in enumerate(cells)}
    selected = {face.number for face in part.faces}
    corners = np.full((len(cells), 8), -1, dtype=np.int64)
    for e, cell in enumerate(cells):
        corners[e, : len(cell.vertices)] = [local[v] for v in cell.vertices]
    physical = tuple(
        ContactFace(face.number, face.vertices, cell.vertices, (), face.number, own)
        for cell, face, own in boundary
    )
    return dict(
        cell_ids=np.asarray([cell.number for cell in cells], dtype=np.int64),
        element_rows=np.asarray([element[cell.number] for cell in cells], dtype=np.int64),
        nvert=np.asarray([len(cell.vertices) for cell in cells], dtype=np.int64),
        vertices=corners.ravel(),
        refs=np.asarray([cell.reference_scale for cell in cells]),
        live=(np.asarray(activity) > 0.0).astype(np.uint8),
        faces=face_records(physical),
        selected=np.asarray([face.number in selected for face in physical], dtype=np.uint8),
        face_cells=np.asarray([cell_of[cell.number] for cell, _, _ in boundary], dtype=np.int64),
    )


# Controller inputs grouped by their invalidation dependencies. inputs() is
# their union, in key order; an in-place update recomputes only the groups
# whose sources changed, keyed as below, and keeps the bound record's
# arrays for the others (the native controller then keeps or shares what
# they derive).
_FACE_KEYS = ("faces",)
_SLAVE_KEYS = ("slave_nodes", "slave_hosts", "slave_reference", "slave_areas")
_ENTRY_KEYS = (
    "slave_entry_offsets",
    "slave_entry_shares",
    "slave_entry_normals",
    "slave_entry_oriented",
    "slave_entry_faces",
    "slave_entry_signs",
    "slave_loop_offsets",
    "slave_loop_vertices",
    "slave_support_nodes",
    "slave_support_hosts",
    "slave_support_reference",
)
_FEATURE_KEYS = (
    "feature_nodes",
    "feature_hosts",
    "feature_reference",
    "feature_loops",
    "feature_owner_of",
    "feature_faces",
    "feature_face_hosts",
)
_GROUP_KEYS = dict(
    faces=_FACE_KEYS,
    slaves=_SLAVE_KEYS,
    entries=_ENTRY_KEYS,
    features=_FEATURE_KEYS,
    volume=("nodal_volume",),
    domain=("nodal_domain",),
    live=("material_live",),
)


def _role_prefix(part: "ContactPartition") -> str:
    if part.setup.forward_pass == part.setup.reverse_pass:
        raise ValueError("native distributed controller requires one physical contact role")
    return "fwd" if part.setup.forward_pass else "b"


def _mesh_group(runtime: "DistributedContact") -> dict[str, npt.NDArray[Any]]:
    """Return M: static mesh, ownership, reference and body rows."""
    part = runtime.part
    return dict(
        mesh_nodes=part.mesh.vertex_ids,
        mesh_hosts=part.mesh.vertex_owners,
        owned=part.mesh.owned_vertices,
        reference=part.setup.ref_coords,
        plate_rows=part.plate_nodes,
        bullet_rows=part.bullet_nodes,
    )


def _check_reference(
    runtime: "DistributedContact", prefix: str, accepted: tuple[ContactFace, ...]
) -> None:
    """Check the reference VALIDITY of owner rows not in `accepted`.

    A verdict is a pure function of the row's coordinate bytes, so the rows
    of an accepted face keep theirs.
    """
    part, kernels = runtime.part, runtime.kernels
    local, reference, epsilon = (
        runtime.local_of,
        part.setup.ref_coords,
        runtime.cfg.contact.quad_degeneracy_eps,
    )
    known_cells, known_loops = (
        {face.owner_vertices for face in accepted},
        {face.vertices for face in accepted},
    )
    cells = [face.owner_vertices for face in part.faces if face.owner_vertices not in known_cells]
    loops = [face.vertices for face in part.faces if face.vertices not in known_loops]
    groups = kernels.owner_groups(
        np.asarray([local[v] for cell in cells for v in cell], dtype=np.int64),
        np.asarray([len(cell) for cell in cells], dtype=np.int64),
    )[2]
    for nv, (ids, vertices) in groups.items():
        if not ids.size:
            continue
        X = reference[vertices]
        sign = (hex_ref if nv == 8 else wedge_ref if nv == 6 else tet_ref)(X)
        valid, margin = (hex_validity if nv == 8 else wedge_validity if nv == 6 else tet_validity)(
            X, sign
        )
        if int((valid != 1).sum()):
            raise RuntimeError(
                f"(VALIDITY) {int((valid != 1).sum())} {prefix} owner elements of {nv} "
                "vertices do not "
                f"certify valid in the reference configuration"
            )
        mirror = (
            kernels.hex_validity
            if nv == 8
            else kernels.wedge_validity
            if nv == 6
            else kernels.tet_validity
        )
        valid_mirror, margin_mirror = mirror(X, sign)
        if not (
            np.array_equal(valid, valid_mirror)
            and np.array_equal(np.asarray(margin), np.asarray(margin_mirror))
        ):
            raise RuntimeError(
                f"(VALIDITY) the {kernels.name} certificate of the {prefix} owner "
                f"elements of {nv} vertices "
                f"disagrees with the reference on the reference configuration: REFUSING the kernels"
            )
    for name, width, check, mirror in (
        ("quad", 4, quad_face_validity, kernels.quad_face_validity),
        ("triangular", 3, triangle_face_validity, kernels.triangle_face_validity),
    ):
        rows = [[local[v] for v in loop] for loop in loops if len(loop) == width]
        if not rows:
            continue
        P = reference[np.asarray(rows, dtype=np.int64)]
        valid = check(P, epsilon)
        if int((valid != 1).sum()):
            raise RuntimeError(
                f"(VALIDITY) {int((valid != 1).sum())} {prefix} {name} faces lack a "
                "regularity certificate "
                f"in the reference configuration"
            )
        if not np.array_equal(valid, mirror(P, epsilon)):
            raise RuntimeError(
                f"(VALIDITY) the {kernels.name} regularity certificate of the {prefix} "
                f"{name} faces disagrees "
                f"with the reference on the reference configuration: REFUSING the kernels"
            )


def _face_group(
    runtime: "DistributedContact", prefix: str, accepted: tuple[ContactFace, ...] = ()
) -> dict[str, list["_FaceRecord"]]:
    """Return F: the owner face records, once their rows are certified."""
    _check_reference(runtime, prefix, accepted)
    return dict(faces=face_records(runtime.part.faces))


def _slave_group(runtime: "DistributedContact") -> dict[str, npt.NDArray[Any]]:
    """Return S: task slaves, hosts, references and effective measures."""
    part = runtime.part
    slaves = np.asarray(sorted(part.assigned_slave_areas), dtype=np.int64)
    metadata = part.assigned_slave_metadata
    return dict(
        slave_nodes=slaves,
        slave_hosts=np.asarray([metadata[int(g)][0] for g in slaves], dtype=np.int64),
        slave_reference=np.asarray([metadata[int(g)][1] for g in slaves], dtype=float).reshape(
            -1, 3
        ),
        slave_areas=np.asarray([runtime.effective_slave_areas[int(g)] for g in slaves]),
    )


def _entry_group(
    part: "ContactPartition", slaves: npt.NDArray[np.int64]
) -> dict[str, npt.NDArray[Any]]:
    """N: the slaves' entry CSR (empty without a table)."""
    return slave_entry_arrays(getattr(part, "assigned_slave_entries", None), slaves)


def _volume_group(part: "ContactPartition") -> dict[str, dict[str, npt.NDArray[np.generic]]]:
    """V: the task slaves' reference volume (nodal)."""
    if part.assigned_slave_volume is None:
        raise ValueError("nodal distributed contact has no task volume support")
    return dict(nodal_volume=part.assigned_slave_volume.native_inputs())


def _domain_group(runtime: "DistributedContact") -> dict[str, "_NodalDomain"]:
    """D: the owned master domain (nodal)."""
    return dict(nodal_domain=nodal_domain_inputs(runtime))


def _live_group(runtime: "DistributedContact") -> dict[str, npt.NDArray[np.uint8]]:
    """Return L: the binary material presence of every owned cell."""
    part = runtime.part
    return dict(
        material_live=(
            np.ones(len(part.mesh.element_ids), dtype=np.uint8)
            if runtime.surface is None
            else (runtime.surface.activity > 0.0).astype(np.uint8)
        )
    )


def _same_array(a: npt.NDArray[Any], b: object) -> bool:
    """Compare arrays by dtype, shape and bytes."""
    return (
        isinstance(a, np.ndarray)
        and isinstance(b, np.ndarray)
        and a.dtype == b.dtype
        and a.shape == b.shape
        and a.tobytes() == b.tobytes()
    )


def _same_group(group: dict[str, npt.NDArray[Any]], data: dict[str, object]) -> bool:
    return all(key in data and _same_array(value, data[key]) for key, value in group.items())


def _same_faces(faces: tuple[ContactFace, ...], recorded: tuple[ContactFace, ...]) -> bool:
    """Check F's key: the same ContactFace objects, element by element."""
    return len(faces) == len(recorded) and all(a is b for a, b in zip(faces, recorded))


def _exact(a: tuple[int | tuple[int, ...], ...], b: tuple[int | tuple[int, ...], ...]) -> bool:
    """Integer tuples by value (exact), anything else only by identity."""
    if a is b:
        return True
    try:
        return type(a) is tuple and type(b) is tuple and bool(a == b)
    except (TypeError, ValueError):
        return False


def _feature_key(
    halo: "FeaturePartition | None",
) -> "_FeatureKey | None":
    return (
        None
        if halo is None
        else (halo.loops, halo.owner_of, halo.face_numbers, halo.face_hosts, halo.metadata)
    )


def _same_features(
    halo: "FeaturePartition | None",
    key: "_FeatureKey | None",
) -> bool:
    """Check E's key: equal loops, owners, faces, hosts; same metadata."""
    if halo is None or key is None:
        return halo is None and key is None
    return (
        halo.metadata is key[4]
        and _exact(halo.loops, key[0])
        and _exact(halo.owner_of, key[1])
        and _exact(halo.face_numbers, key[2])
        and _exact(halo.face_hosts, key[3])
    )


def _mesh_sources(
    runtime: "DistributedContact",
) -> (
    "tuple[tuple[MeshPartition, ContactSetup, npt.NDArray[np.int64], "
    "npt.NDArray[np.int64], tuple[Any, ...], ContactKernels], "
    "tuple[str, float, bool]]"
):
    """Return M's key: the sources' identities and configuration values."""
    part, cfg = runtime.part, runtime.cfg
    return (
        (
            part.mesh,
            part.setup,
            part.plate_nodes,
            part.bullet_nodes,
            part.master_cells,
            runtime.kernels,
        ),
        (cfg.contact.kn_mode, float(cfg.contact.quad_degeneracy_eps), runtime.surface is None),
    )


def _domain_sources(
    runtime: "DistributedContact",
) -> "_DomainSources":
    """Return replace-only surface generations, or (None, None) if static.

    The mesh key separately covers numbering and immutable reference cells.
    None on BoundContactInputs.domain means that no domain generation was
    recorded.
    """
    surface = runtime.surface
    return (None, None) if surface is None else (surface.master_boundary, surface.master_activity)


@dataclass(frozen=True, slots=True)
class BoundContactInputs:
    """Replace-only controller inputs and their identifying source handles.

    The mapping is shallow and read-only; its arrays remain shared. Forks
    keep this binding with their controller, and rollback restores both
    together. This is input ownership metadata, not a contact diagnostic
    record.
    """

    mesh: tuple
    faces: tuple[ContactFace, ...]
    entries: "SlaveEntries | None"
    features: "_FeatureKey | None"
    volume: "VolumeTable | None"
    domain: "_DomainSources | None"
    data: MappingProxyType[str, object]

    @classmethod
    def of(cls, runtime: "DistributedContact", data: dict[str, object]) -> "BoundContactInputs":
        part = runtime.part
        return cls(
            mesh=_mesh_sources(runtime),
            faces=part.faces,
            entries=getattr(part, "assigned_slave_entries", None),
            features=_feature_key(part.features),
            volume=getattr(part, "assigned_slave_volume", None),
            domain=_domain_sources(runtime) if "nodal_domain" in data else None,
            data=MappingProxyType(dict(data)),
        )


@dataclass(slots=True)
class NativeContactBoundary:
    """One partition binding; the native owner keeps state and payloads."""

    partition: "ContactPartition"
    extension: ModuleType
    controller: "NativeController"
    parameters: dict[str, float]
    input_binding: "BoundContactInputs | None" = None

    @classmethod
    def build(cls, runtime: "DistributedContact") -> "NativeContactBoundary":
        with ds.collective_phase(runtime.comm, "native contact persistent inputs"):
            construct = runtime.kernels.distributed_contact
            if construct is None:
                raise ValueError("distributed contact requires a native controller")
            data, policy, parameters = cls.inputs(runtime)
            extension = importlib.import_module(_CPP_MODULE)
        lending = policy.get("lend_bytes", 0) > 0
        if lending:
            # the node-shared lending window is set up inside the
            # controller's construction on every rank (a setup-time
            # collective): its calls enter the communication record here,
            # its collective release at exit
            setup_before = dict(extension.node_lending_setup_calls())
        controller = construct(runtime.comm.py2f(), data, policy)
        if lending:
            for key, count in extension.node_lending_setup_calls().items():
                ds.COMMUNICATION.mpi[key] += count - setup_before.get(key, 0)
            _register_lending_release(extension)
        return cls(
            runtime.part, extension, controller, parameters, BoundContactInputs.of(runtime, data)
        )

    @staticmethod
    def inputs(
        runtime: "DistributedContact",
    ) -> tuple[dict[str, object], dict[str, float], dict[str, float]]:
        """Build the native construction mappings; callers agree failures.

        Return (data, policy, parameters). data combines mesh ownership and
        reference rows, task slaves/hosts/reference areas, entry CSR, face
        records and optional feature/nodal-volume/domain/live-cell groups.
        Policy supplies search, batching, peer-window and lending controls;
        parameters supplies law/time/execution settings at evaluation.
        The C++ DistributedBoundary comment records shapes and result keys.
        """
        cfg, part = runtime.cfg, runtime.part
        prefix = _role_prefix(part)
        # The union of the input groups, in the key order of the original
        # single expression
        faces = _face_group(runtime, prefix)
        slaves = _slave_group(runtime)
        data: dict[str, object] = dict(
            _mesh_group(runtime), **slaves, **_entry_group(part, slaves["slave_nodes"])
        )
        data.update(faces, generation=1)
        data.update(_feature_group(part))
        if cfg.contact.kn_mode == "nodal":
            data.update(_volume_group(part))
            data.update(_domain_group(runtime))
            # Hard-deletion receipts cover either body. Keep the complete
            # physical-owner presence at this generation, independent of
            # contact-task migration and retained/dropped slave stars.
            data["material_cells"] = part.mesh.element_ids
            data.update(_live_group(runtime))
        return (
            data,
            NativeContactBoundary._policy(runtime),
            NativeContactBoundary._parameters(runtime),
        )

    @staticmethod
    def _policy(runtime: "DistributedContact") -> dict[str, float]:
        cfg, part = runtime.cfg, runtime.part
        policy = dict(
            active_min=ACTIVITY_FLOOR + 1e-8,
            hysteresis=cfg.contact.face_hysteresis,
            quad_epsilon=cfg.contact.quad_degeneracy_eps,
            query_batch=cfg.parallel.contact_query_batch,
            peer_window=cfg.parallel.contact_peer_window,
            mutable_surface=runtime.surface is not None,
            reverse=part.setup.reverse_pass,
            h_min=part.setup.h_min,
            topk=cfg.contact.rev_topk,
            reply_threads=cfg.parallel.contact_reply_threads,
            lend_bytes=(
                int(cfg.parallel.contact_lend_bytes)
                if getattr(cfg.parallel, "contact_core_lending", "off") == "lend"
                else 0
            ),
        )
        if getattr(cfg.parallel, "constitutive_core_lending", "off") == "lend":
            # the constitutive lending window's own lines in the same node
            # window (a second line array)
            policy["constitutive_lending"] = 1
        # Boundary key; the physical search horizon is needed even
        # when this view has no shared-feature evidence.
        policy["feature_h"] = part.setup.h_contact
        return policy

    @staticmethod
    def _parameters(runtime: "DistributedContact") -> dict[str, float]:
        cfg, setup = runtime.cfg, runtime.part.setup
        from imppy.contact.setup import native_law_parameters

        parameters = native_law_parameters(cfg, setup, runtime.kernels, one_body=True)
        if getattr(cfg.output, "contact_diagnostics", False):
            parameters["record"] = True
        return parameters

    def _update_request(
        self, runtime: "DistributedContact"
    ) -> "tuple[tuple[str,...], dict[str, object], BoundContactInputs] | None":
        """Prepare changed controller-input groups and their new binding.

        Recompute each changed group with its original producer. Return
        (names, changed arrays, input_binding), or None to request a full
        rebuild when the producer, mesh, configuration or group inventory
        changed. This preparation is rank-local and preserves controller
        semantics.
        """
        input_binding = self.input_binding
        if input_binding is None or NativeContactBoundary.inputs is not _INPUTS:
            return None
        mesh = _mesh_sources(runtime)
        if not (
            all(a is b for a, b in zip(input_binding.mesh[0], mesh[0]))
            and input_binding.mesh[1] == mesh[1]
        ):
            return None
        part = runtime.part
        data, changed = dict(input_binding.data), []
        slaves = _slave_group(runtime)
        if not _same_group(slaves, data):
            changed.append("slaves")
            data.update(slaves)
        entries = getattr(part, "assigned_slave_entries", None)
        if "slaves" in changed or entries is not input_binding.entries:
            group = _entry_group(part, slaves["slave_nodes"])
            if bool(group) != ("slave_entry_offsets" in data):
                return None
            changed.append("entries")
            data.update(group)
        if not _same_faces(part.faces, input_binding.faces):
            changed.append("faces")
            data.update(_face_group(runtime, _role_prefix(part), input_binding.faces))
        if not _same_features(part.features, input_binding.features):
            feature_data = _feature_group(part)
            if bool(feature_data) != ("feature_nodes" in data):
                return None
            for key in _FEATURE_KEYS:
                data.pop(key, None)
            changed.append("features")
            data.update(feature_data)
        if runtime.cfg.contact.kn_mode == "nodal":
            volume = part.assigned_slave_volume
            if volume is not input_binding.volume:
                changed.append("volume")
                data.update(_volume_group(part))
            domain = _domain_sources(runtime)
            if (
                input_binding.domain is None
                or "faces" in changed
                or domain[0] is not input_binding.domain[0]
                or domain[1] is not input_binding.domain[1]
            ):
                changed.append("domain")
                data.update(_domain_group(runtime))
            live = _live_group(runtime)
            if not _same_group(live, data):
                changed.append("live")
                data.update(live)
        delta = {key: data[key] for name in changed for key in _GROUP_KEYS[name] if key in data}
        return tuple(changed), delta, BoundContactInputs.of(runtime, data)

    def fork(self) -> "NativeContactBoundary":
        return replace(self, controller=self.controller.fork())

    def report_metrics(self, runtime: "DistributedContact") -> dict[str, Any]:
        """Detached native details at an explicit observation boundary.

        An active controller cannot expose mutable per-call maps. Its
        shared lending record remains available through the process-wide
        reader, including constitutive windows after the last contact
        evaluation.
        """
        try:
            return self.controller.metrics
        except RuntimeError:
            if getattr(runtime.cfg.parallel, "contact_core_lending", "off") == "lend":
                return {"lending": dict(self.extension.contact_lending_counters())}
            return {}

    @staticmethod
    def lifecycle_metrics(
        runtime: "DistributedContact", values: dict[str, int | dict[str, int]]
    ) -> None:
        for name, value in values.items():
            if name == "mpi":
                if not isinstance(value, dict):
                    raise TypeError("MPI lifecycle counts must be a mapping")
                for key, count in value.items():
                    ds.COMMUNICATION.mpi[key] += count
            else:
                previous = getattr(runtime.stats, name)
                setattr(
                    runtime.stats,
                    name,
                    max(previous, value) if name.endswith("_peak") else previous + value,
                )

    @staticmethod
    def lifecycle_inputs(
        runtime: "DistributedContact",
    ) -> dict[
        str, dict[int, int | tuple[Any, ...]] | list[tuple[Any, ...]] | npt.NDArray[np.int64]
    ]:
        return dict(
            nodes=runtime.nodes,
            faces=face_records(runtime.faces),
            metadata=runtime.metadata,
            task_metadata=runtime.task_metadata,
            homes=runtime.task_homes,
            areas=runtime.part.assigned_slave_areas,
            effective=runtime.effective_slave_areas,
            overrides=runtime.home_overrides,
            home_nodes=set(runtime._home_metadata),
            step=runtime.state.last_step[0],
        )

    @classmethod
    def migrate(cls, runtime: "DistributedContact", destinations: dict[int, int]) -> bool:
        started = time.perf_counter()
        extension = importlib.import_module(_CPP_MODULE)
        error, data, backend, staged = "", {}, None, None
        try:
            destinations = dict(destinations)
            if any(
                type(node) is not int or type(peer) is not int
                for node, peer in destinations.items()
            ):
                raise ValueError("contact migration identities must be integers")
            data = cls.lifecycle_inputs(runtime)
            # The native lifecycle publishes into its argument before
            # returning. Keep that publication private until entry/volume
            # custody agrees.
            staged = copy.deepcopy(runtime.state)
            backend = native_history(staged, extension)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        out = extension.migrate_contact(
            runtime.comm.py2f(),
            backend,
            data,
            dict(
                destinations=destinations,
                batch=runtime.cfg.parallel.contact_query_batch,
                window=runtime.cfg.parallel.contact_peer_window,
                boundary_error=error,
            ),
        )
        # the entry tables travel with their custody beside the native
        # lifecycle (which carries the per-node scalars): collective on
        # every rank, applied only when the migration changed custody
        from imppy.contact.distributed.migration import route_slave_entries

        routed = route_slave_entries(
            runtime.comm,
            getattr(runtime.part, "assigned_slave_entries", None),
            dict(destinations) if not error else {},
            runtime.stats,
        )
        volume = getattr(runtime.part, "assigned_slave_volume", None)
        if (
            runtime.cfg.contact.kn_mode == "nodal"
        ):  # configuration-global protocol; empty custodians participate
            from imppy.contact.distributed.volume import route_slave_volume

            volume = route_slave_volume(
                runtime.comm, volume, dict(destinations) if not error else {}, runtime.stats
            )
        with ds.collective_phase(runtime.comm, "contact migrated entry custody"):
            # the moved tables cover exactly the moved measures: a
            # disagreement is a carrier fault
            if (
                routed is not None
                and out["moved"]
                and out["changed"]
                and set(routed) != set(out["areas"])
            ):
                raise ValueError(
                    "contact entry tables and slave measures disagree after the migration"
                )
            if runtime.cfg.contact.kn_mode == "nodal" and (
                volume is None or set(volume) != set(out["areas"])
            ):
                raise ValueError(
                    "contact volume support and slave measures disagree after the migration"
                )
            if out["moved"] and out["changed"]:
                if staged is None:
                    raise RuntimeError("contact migration has no staged history")
                nodes = out["nodes"]
                faces = tuple(ContactFace.from_record(row) for row in out["faces"])
                metadata = {
                    node: (host, np.asarray(ref)) for node, (host, ref) in out["metadata"].items()
                }
                task_metadata = {
                    node: (host, np.asarray(ref))
                    for node, (host, ref) in out["task_metadata"].items()
                }
                part = replace(
                    runtime.part,
                    assigned_slave_areas=out["areas"],
                    assigned_slave_entries=routed,
                    assigned_slave_metadata={node: task_metadata[node] for node in out["areas"]},
                    assigned_slave_volume=volume,
                )
        cls.lifecycle_metrics(runtime, out["metrics"])
        if not out["moved"]:
            return False
        if out["changed"]:
            assert staged is not None  # Validated in the custody agreement.
            restore_contact_state(runtime.state, staged, keep_kinematic_cell=True)
            runtime.nodes = nodes
            runtime.faces = faces
            runtime._view_generation = 0  # the next evaluation resends its view
            runtime.metadata = metadata
            runtime.task_metadata = task_metadata
            runtime.task_homes = out["homes"]
            runtime.effective_slave_areas = out["effective"]
            runtime.part = part
            runtime._compact_setup = None
        runtime.home_overrides = out["overrides"]
        runtime.migration_routes_active = True
        runtime.balance_ready = False
        runtime.stats.migration_calls += 1
        runtime.stats.migrated_slaves += sum(
            peer != runtime.comm.rank for peer in destinations.values()
        )
        runtime.stats.migration_seconds += time.perf_counter() - started
        return True

    @classmethod
    def close_surface(
        cls,
        runtime: "DistributedContact",
        displacement: npt.ArrayLike,
        removed: list[Any],
        step: int,
        *,
        defer_body: bool = False,
    ) -> "ContactStepAccum":
        from imppy.contact.state import ContactStepAccum

        extension = importlib.import_module(_CPP_MODULE)
        error, backend, data = "", None, {}
        ref = u = np.empty((0, 3))
        previous = None
        try:
            data = cls.lifecycle_inputs(runtime)
            data.update(
                owner_faces=face_records(runtime.part.faces),
                mesh_nodes=runtime.part.mesh.vertex_ids,
                owned=runtime.part.mesh.owned_vertices,
            )
            backend = native_history(runtime.state, extension)
            ref = runtime.part.setup.ref_coords
            u = np.asarray(displacement).reshape(3, -1).T
            previous = runtime.previous_mesh_coords
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        out = extension.close_contact_surface(
            runtime.comm.py2f(),
            backend,
            data,
            dict(
                removed=removed,
                step=step,
                window=runtime.cfg.parallel.contact_peer_window,
                boundary_error=error,
                defer_body=bool(defer_body),
            ),
            ref,
            u,
            previous,
        )
        cls.lifecycle_metrics(runtime, out["metrics"])
        runtime.faces = tuple(ContactFace.from_record(row) for row in out["faces"])
        runtime._view_generation = 0  # the next evaluation resends its view
        for key in ("pairs_closed", "keys_remapped"):
            runtime.surface_events[key] += out[key]
        return ContactStepAccum(**out["acc"])

    def evaluate(
        self,
        runtime: "DistributedContact",
        u_h: "NodalField",
        v_h: "NodalField",
        dt: float,
        *,
        do_viz: bool,
        force_vec: "ArrayVector",
        history_force_vec: "ArrayVector",
        penH1: "ArrayField | None",
        maskH1: "ArrayField | None",
        reactH1: "ArrayField | None",
        mlump_arr: npt.ArrayLike,
        step: int,
        t_now: float,
        report: Callable[..., Any] = print,
        speculative: bool = False,
        cell_activity: npt.NDArray[np.float64] | None = None,
        removal_event: bool = False,
    ) -> dict[str, Any]:
        """Evaluate a native transaction and publish its completed fields.

        An exposed-boundary request can gather detached geometry and retry
        evaluation before any physical history or completed fields are
        published.
        """
        nv, state = self.partition.setup.n_verts, runtime.state
        # Any local input/plan error enters the native boundary agreement.
        # Do not raise here while another worker has entered the
        # controller.
        error, backend, reconfiguration = "", None, None
        update = input_binding = None
        view_generation = None
        started = time.perf_counter()
        u = v = mass = np.empty((0, 3))
        visualization: tuple[tuple[ArrayField, int, int], ...] = ()
        try:
            view_generation = runtime._view_generation
            if self.partition is not runtime.part:
                request = self._update_request(runtime)
                view = dict(
                    nodes=runtime.nodes,
                    faces=face_records(runtime.faces),
                    metadata=runtime.metadata,
                )
                if request is None:
                    data, policy, _ = self.inputs(runtime)
                    reconfiguration = (data, policy, view)
                    input_binding = BoundContactInputs.of(runtime, data)
                else:
                    # Send only changed input groups to the native
                    # replacement controller.
                    changed, delta, input_binding = request
                    policy = self._policy(runtime)
                    update = (delta, policy, view, changed)
            u = as_array(u_h.vec).reshape(3, nv).T
            v = as_array(v_h.vec).reshape(3, nv).T
            mass = np.asarray(mlump_arr).reshape(3, nv).T
            backend = native_history(state, self.extension)
            if not isinstance(force_vec, PhysicalVector) or not isinstance(
                history_force_vec, PhysicalVector
            ):
                raise TypeError("distributed contact requires physical force vectors")
            if runtime._stiffness_vector is None:
                runtime._stiffness_vector = force_vec.CreateVector()
            stiffness = runtime._stiffness_vector
            vectors = (force_vec, history_force_vec, stiffness)
            if (
                runtime._publication_plan is None
                or runtime._publication_vectors is None
                or any(a is not b for a, b in zip(vectors, runtime._publication_vectors))
            ):
                runtime._publication_plan = ds.prepare_owner_publication(*vectors)
                runtime._publication_vectors = vectors
            publication = runtime._publication_plan
            if do_viz:
                if penH1 is None or maskH1 is None or reactH1 is None:
                    raise ValueError(
                        "contact visualization requires penetration, mask and reaction fields"
                    )
                visualization = ((penH1, 9, 1), (maskH1, 10, 1), (reactH1, 11, 3))
                for field, _, width in visualization:
                    as_array(field.vec).reshape(width, nv)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        parameters: dict[str, object] = dict(
            self.parameters,
            dt=dt,
            time=t_now,
            step=step,
            viz=do_viz,
            speculative=speculative,
            removal_event=removal_event,
            published=True,
            dump=runtime.cfg.debug.residue_dump_step == step and not speculative,
            previous_step=state.last_step[0],
            recall_warned=state.recall_warned[0],
            boundary_error=error,
        )
        parameters.update(
            reverse_reset=state.rev_reset_flag[0],
            reverse_filter=tuple(
                state.rev_filt_stats[key] for key in ("total", "on_reset", "nodes_on_reset")
            ),
            known_view_generation=view_generation,
        )
        if reconfiguration is not None:
            parameters["reconfigure"] = reconfiguration
        if update is not None:
            parameters["update"] = update
        _marshal = time.perf_counter() - started
        runtime.stats.wrapper_seconds += _marshal
        runtime.stats.wrapper_marshal_seconds += _marshal  # marshalling
        before = self.controller.metric_counters
        raw = self.controller.evaluate(backend, parameters, u, v, mass, cell_activity)
        if "exposed_requests" in raw:
            from imppy.contact.exposed import distributed_witnesses

            choices, frozen_u, frozen_activity = distributed_witnesses(
                runtime, u, cell_activity, raw["exposed_requests"]
            )
            parameters.update(
                exposed_faces=choices,
                exposed_displacement=frozen_u,
                exposed_activity=frozen_activity,
            )
            raw = self.controller.evaluate(backend, parameters, u, v, mass, cell_activity)
            if "exposed_requests" in raw:
                raise RuntimeError("exposed boundary retry did not complete its geometric proof")
        self.partition = runtime.part
        if input_binding is not None:
            self.input_binding = (
                input_binding  # rebound with the controller it describes, only after success
            )
        started = time.perf_counter()
        after = self.controller.metric_counters
        for key, count in after["mpi"].items():
            ds.COMMUNICATION.mpi[key] += count - before["mpi"][key]
        for key, value in after.items():
            if key == "mpi":
                continue
            if key.endswith("_peak") or key == "local_active":
                setattr(
                    runtime.stats,
                    key,
                    value if key == "local_active" else max(getattr(runtime.stats, key), value),
                )
            elif hasattr(
                runtime.stats, key
            ):  # Stats classes without optional fields lack newer counters
                setattr(runtime.stats, key, getattr(runtime.stats, key) + value - before[key])
        rows, values = raw["owner_rows"], raw["owner_values"]
        for vector, start in (
            (force_vec, 0),
            (history_force_vec, 3),
            (stiffness, 6),
        ):
            target = as_array(vector).reshape(3, nv)
            target.fill(0.0)
            target[:, rows] = values[:, start : start + 3].T
        ds.publish_owned_batch(publication)
        for field, begin, width in visualization:
            target = as_array(field.vec).reshape(width, nv)
            target.fill(0.0)
            target[:, rows] = (
                values[:, begin : begin + width] > 0.0
                if field is maskH1
                else values[:, begin : begin + width]
            ).T
            ds.publish_owned(field.vec)
        result = {
            key: int(value)
            if key in COUNT_DIAGNOSTICS or key in ("n_master_eroded", "face_inverted")
            else value
            for key, value in raw["diagnostics"].items()
        }
        runtime.record_rows = raw.get(
            "_record"
        )  # the rank-local record, a top-level output (never reduced)
        result["validity"] = dict(
            zip(
                ("degenerate", "degenerate_el", "disagreement", "folded", "inverted", "undecided"),
                raw["validity"],
            )
        )
        result["rev_rejected_by"] = dict(zip(("cone", "deep", "grazing"), raw["rejections"]))
        result["knode_acc"], result["cnode_acc"] = as_array(stiffness).reshape(3, nv)[:2].copy()
        result.update(
            opposite_diagnostic={},
            opposite_overlap_measured=False,
            pairs_fwd=None,
            pairs_rev=None,
            fric_smags=None,
        )
        if runtime.cfg.debug.fric_debug and step % 200 == 0:
            samples = runtime.comm.gather(raw["_fric_smags"], root=0)
            ds.COMMUNICATION.mpi["gather"] += 1
            if samples is not None:
                result["fric_smags"] = [value for values in samples for value in values]
        state.last_step[0], state.recall_warned[0] = step, raw["recall_warned"]
        if (
            raw["view_generation"] != runtime._view_generation
        ):  # a view built since the one this driver holds
            runtime.view_changed(self.controller)  # materialized on first use
        runtime._view_generation = raw["view_generation"]
        runtime.previous_mesh_coords = raw["mesh_coordinates"]
        runtime.owner_damping_endpoint = OwnerDampingEndpoint(*raw["owner_damping"])
        runtime.last_force_abs, runtime.last_bullet_force_z = (
            raw["force_absolute"],
            raw["bullet_force_z"],
        )
        runtime.last_active, runtime.balance_ready = result["n_active"], True
        runtime.stats.balance_active_peak = raw["active_peak"]
        runtime.damp_stats.update(
            zip(("min_work", "injection_events", "injection_energy"), raw["damping_statistics"])
        )
        state.damp_stats.update(runtime.damp_stats)
        if runtime.part.setup.reverse_pass:
            state.rev_filt_stats.update(
                zip(("total", "on_reset", "nodes_on_reset"), raw["reverse_filter"])
            )
        for key, value in raw["cp"].items():
            geometry._CP_STATS[key] = (
                max(geometry._CP_STATS[key], value)
                if key in ("cert_boxes_max", "gain_max")
                else geometry._CP_STATS[key] + value
            )
        for key, value in raw["fd"].items():
            geometry._FD_STATS[key] += value
        for _, message in raw["warnings"]:
            report(message)
        _publish = time.perf_counter() - started
        runtime.stats.wrapper_seconds += _publish
        runtime.stats.wrapper_publish_seconds += _publish  # publication and scatter
        return result


# Retain the admitted input producer identity. Replacing it requests a
# full rebuild rather than reusing groups produced by another callable.
_INPUTS = NativeContactBoundary.inputs
