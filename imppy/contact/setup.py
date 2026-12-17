"""Post-mesh contact geometry, positive reference-volume episode stiffness.

Configuration chooses a dimensionless stiffness multiplier. Unique active
volume-element elastic blocks determine Kn at admission. Kn remains fixed
for the node/opposing-body episode. The passive birth offset is retained
under load; same-coordinate material removal may increase it only to
prevent an increase of compression/storage (state.engage_update).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from itertools import chain, pairwise
from typing import TYPE_CHECKING

import numpy as np

from imppy.config import contact_ceiling_factor
from imppy.mpi import distributed as ds
from imppy.reporting.console import Console

# `from __future__ import annotations` above makes EVERY annotation lazy,
# so `cfg: Config` never evaluates Config at run time and needs no quotes.
# The import exists only for readers and type checkers.
if TYPE_CHECKING:
    from typing import Literal

    from mpi4py.MPI import Intracomm

    from imppy.config import Config
    from imppy.contact.distributed.entries import SlaveEntries
    from imppy.contact.distributed.solver import ContactPartition
    from imppy.contact.distributed.surface import ContactFace
    from imppy.contact.features import FeatureBinding
    from imppy.contact.kernels import ContactKernels
    from imppy.contact.membership import TopologyCells
    from imppy.contact.surface import ElementBlocks, FaceAdjacency, LayerStiffness, ShareTable
    from imppy.fem.topology import TopologyView

    EntryKinds = dict[str, Literal["absent"] | dict[str, int]]


from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy.typing as npt

from imppy.contact.geometry import polygon_normal_newell
from imppy.contact.role import pass_weight, role_nodes_disjoint, role_resolve
from imppy.contact.spatial import owner_groups
from imppy.contact.surface import (
    assemble_node_blocks,
    build_face_adjacency,
    element_blocks_table,
    entry_table,
    face_share_arrays,
    flat_tip_nodes,
    layer_stiffness,
    owner_centres,
    slave_measure,
)
from imppy.fem import validity as _validity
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


def _startup_reduced_mass(slave: float, master: float, weight_square_bound: float) -> float | None:
    """Reciprocal pair bound; None means both sides encode fixed zero mass.

    Scale before division so a heavy master / tiny slave cannot overflow.
    Unrepresentable positive effective mass remains zero and is refused by
    the unchanged oscillator/controller; no positive mass floor is
    invented.
    """
    m, M, B = float(slave), float(master), float(weight_square_bound)
    if (
        not math.isfinite(m)
        or m < 0.0
        or math.isnan(M)
        or M <= 0.0
        or not math.isfinite(B)
        or B <= 0.0
    ):
        raise ValueError("invalid startup reduced-mass bound")
    if math.isinf(M):
        return m if m > 0.0 else None
    scale = min(m, M) if m > 0.0 else M
    return scale / ((scale / m if m > 0.0 else 0.0) + B * (scale / M))


@dataclass(frozen=True, slots=True)
class ContactSetup:
    """Derived contact scalars.

    Built once, after the mesh, never mutated.
    """

    n_verts: int
    ref_coords: np.ndarray  # (nv, 3) reference nodal coordinates
    h_min: float
    h_contact: float  # [m] plate-bottom minimum edge, floored at h_min
    d_kin: float  # [m]  handover depth = contact element size

    sigma_cap: float  # +inf: no empirical contact pressure cap
    tau_max: float  # zero: no empirical contact shear cap
    kn: float  # unit normal coefficient; each point carries alpha=Kn [N/m]
    cn: float  # zero: damping is the per-point coefficient tau*Kn [N s/m]
    kt: float  # dimensionless ratio Kt/Kn

    # --- the selected direction  ---------------------------
    # One full-law node-to-segment direction per run, resolved from
    # contact.role by imppy/contact/role.py. The *_search flags are the
    # directions that SEARCH: the selected one, plus the unselected one
    # when debug.opposite_overlap arms the force-free diagnostic search.
    role: str  # 'bullet_slave' | 'plate_slave'
    forward_pass: bool  # bullet nodes against plate faces carry the law
    reverse_pass: bool  # plate nodes against bullet faces carry the law
    forward_search: bool  # the forward search runs
    reverse_search: bool  # the reverse search runs
    opposite_diag: bool  # debug.opposite_overlap
    global_n_verts: int | None = None  # fixed whole-mesh count, before MPI ghost duplication

    @property
    def forward_search_zmin(self) -> float:
        """Existing ballistic forward-search lower band [m], inclusive."""
        return -2.0 * self.h_min

    def startup_bound(
        self,
        cfg: Config,
        topology: ContactTopology,
        mass: npt.ArrayLike,
        *,
        comm: Intracomm | None = None,
        nodal_startup: tuple[
            npt.NDArray[np.int64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
        ]
        | None = None,
        master_nodes: npt.ArrayLike | None = None,
    ) -> float:
        """Return a conservative startup pair bound with master inertia.

        master_nodes, when supplied, must contain ALL local vertices of the
        potential master material body, including interior vertices exposed
        by later erosion. Pool every component of a component-major mass
        vector. None retains the original global master reference and its
        scalar division formula. Every path uses the smallest positive
        component mass of each slave; zero components encode fixed
        coordinates. This is a pair reference ceiling, not an assembled
        many-pair or variable-step stability certificate; stepping supplies
        current rows.
        """
        from imppy.contact.law import oscillator_step
        from imppy.contact.state import _PARTITION_TOL

        # Agree fallible LOCAL authority preparation before any rank enters
        # the original MINs. An explicit empty set is a valid empty MPI
        # part; mixed presence is an error, not a rank-local global/body
        # fallback.
        with ds.collective_phase(
            comm, "contact startup master mass authority", max_count=2
        ) as authority:
            authority[0] = float(master_nodes is None)
            authority[1] = float(master_nodes is not None)
            values = np.asarray(mass)
            nv = self.n_verts
            if (
                values.ndim != 1
                or values.size not in (nv, 3 * nv)
                or values.dtype.kind not in "fiu"
                or not np.all(np.isfinite(values))
                or np.any(values < 0.0)
            ):
                raise ValueError("invalid startup component-major mass storage")
            components = values.reshape((-1, nv)) if nv else values.reshape((1, 0))
            if components.dtype != np.float64:
                converted = components.astype(float)
                if not np.all(np.isfinite(converted)) or np.any(
                    (components > 0.0) & (converted == 0.0)
                ):
                    raise ValueError("unrepresentable startup component mass")
                components = converted
            values = components.reshape(-1)
            slave_mass = np.min(components, axis=0, where=components > 0.0, initial=np.inf)
            slave_mass[np.isinf(slave_mass)] = 0.0
            if master_nodes is None:
                positive = values[values > 0.0]
            else:
                nodes = np.asarray(master_nodes)
                if (
                    nodes.ndim != 1
                    or nodes.dtype.kind not in "iu"
                    or np.any(nodes < 0)
                    or np.any(nodes >= nv)
                    or np.any(nodes[1:] <= nodes[:-1])
                ):
                    raise ValueError("invalid complete master-body mass authority")
                slots = (
                    np.concatenate([nodes + c * nv for c in range(values.size // nv)])
                    if nv
                    else nodes
                )
                selected = values[slots]
                positive = selected[selected > 0.0]
            smallest = float(np.min(positive, initial=np.inf))
        if authority[0] and authority[1]:
            raise ValueError("startup master-body authority availability differs across ranks")
        body_reference = bool(authority[1])
        global_vertices = getattr(self, "global_n_verts", None)
        vertices = int(self.n_verts if global_vertices is None else global_vertices)
        if comm is not None:
            smallest = ds.reduce_min(comm, smallest)
            vertices = int(ds.reduce_max(comm, vertices))
        # sum N_j^2 <= max|N_j| sum|N_j| for every admitted partition.
        weight_square_bound = (1.0 + _PARTITION_TOL) * (1.0 + (2 * vertices + 1) * _PARTITION_TOL)
        bound = 1e9
        if math.isfinite(smallest) or body_reference:
            # (nodal penalty reference) per slave node the ceiling of its
            # pairs' stiffness: K_n = factor series(K_s, rho_m A_s)
            # <= factor K_s(n) <= factor lambda_max(D_s) for ANY contact
            # direction (the nodal contact scale); where retained orphans
            # can occur (deletion enabled) their carried all-face K_s
            # bounds their path too. The law's tangential / friction factor
            # on it, and the same damping c = tau K
            factor = nodal_penalty_multiplier(cfg, self)
            friction_factor = math.hypot(1.0, cfg.scenario.mu_fric)
            tangential_ratio = cfg.contact.friction_penalty_factor
            ratio = max(tangential_ratio, friction_factor)
            damping_factor = 1.0 if cfg.contact.friction_use_spring_only else friction_factor
            # The MPI startup view has no serial volume layer. Its root
            # producer supplies only each physical owner's scalar
            # envelopes; local mass is already authoritative there.
            # Reference volume stars stay with spatial contact custodians,
            # without replication or a startup mass fetch. Agree local
            # input/arithmetic failure before any rank enters the final
            # MIN.
            with ds.collective_phase(comm, "contact nodal startup bound"):
                support: Iterable[tuple[int, float, float, float]]
                if nodal_startup is None:
                    layer = topology.layer_stiffness[0]
                    if layer is None:
                        raise ValueError(
                            "nodal startup needs volume-layer bounds or owned scalar envelopes"
                        )
                    local_support = []
                    for reverse, on in ((False, self.forward_pass), (True, self.reverse_pass)):
                        if not on:
                            continue
                        K = layer.plate_K if reverse else layer.bullet_K
                        slave_nodes = (
                            topology.plate_slave_nodes if reverse else topology.slave_nodes
                        )
                        if len(slave_nodes) == 0:
                            continue
                        if layer.node_Dmax is None or K is None:
                            raise ValueError("nodal startup requires nodal stiffness and bounds")
                        for node in slave_nodes:
                            local_support.append(
                                (
                                    node,
                                    layer.node_Dmax[node],
                                    K[node],
                                    nodal_damping_time(cfg, layer, reverse, node),
                                )
                            )
                    support = local_support
                    orphans = topology.adjacency is not None
                else:
                    if len(nodal_startup) != 4:
                        raise ValueError(
                            "nodal startup envelopes require rows, Dmax, carried K and tau"
                        )
                    rows, maxima, carried_values, times = (np.asarray(a) for a in nodal_startup)
                    if (
                        rows.ndim != 1
                        or rows.dtype.kind not in "iu"
                        or any(a.shape != rows.shape for a in (maxima, carried_values, times))
                        or np.any(rows < 0)
                        or np.any(rows >= self.n_verts)
                        or np.any(rows[1:] <= rows[:-1])
                        or any(
                            not np.all(np.isfinite(a)) or np.any(a < 0.0)
                            for a in (maxima, carried_values, times)
                        )
                    ):
                        raise ValueError("invalid owned nodal startup envelopes")
                    support = zip(rows, maxima, carried_values, times)
                    orphans = cfg.active_cells_mutable
                for node, maximum, carried, tau in support:
                    m = float(slave_mass[node])
                    if body_reference:
                        effective = _startup_reduced_mass(m, smallest, weight_square_bound)
                        if effective is None:
                            continue  # both sides fixed: no oscillator
                    else:
                        effective = smallest / (
                            (smallest / m if m > 0.0 else 0.0) + weight_square_bound
                        )
                    Kb = factor * (
                        max(float(maximum), float(carried)) if orphans else float(maximum)
                    )
                    if Kb > 0.0:
                        bound = min(
                            bound,
                            contact_ceiling_factor(cfg)
                            * oscillator_step(
                                ratio * Kb, damping_factor * float(tau) * Kb, effective
                            ),
                        )
            if comm is not None:
                bound = ds.reduce_min(comm, bound)
            return bound
        if comm is not None:
            bound = ds.reduce_min(comm, bound)
        return bound


@dataclass(frozen=True, slots=True)
class ContactInitialization:
    """Derived serial/partitioned construction data, never user config.

    MeshPartition distributes optional contact payloads before this owner
    is assembled; serial topology remains staged after kernel selection.
    """

    setup: ContactSetup
    partition: ContactPartition | None = None

    def entry_kinds(self, topo: ContactTopology) -> EntryKinds | None:
        """Return the entry kinds of the topology the digest names."""
        return (
            self.partition.entry_kinds if self.partition is not None else contact_entry_kinds(topo)
        )

    def counters(self, cfg: Config, digest: str, comm: Intracomm) -> dict | None:
        if self.partition is None:
            return None
        return {
            "ranks": int(comm.size),
            "contact_steps": 0,
            "endpoint_call": 0,
            "trial_call": 0,
            "contact_ghost_vertices_peak_sum": 0,
            "contact_exchange_bytes": 0,
            "contact_active_max": 0,
            "contact_force_abs_sum": 0.0,
            "topology_sha256": digest,
            "mpi_contact_mode": cfg.parallel.mpi_contact_mode,
            "contact_partitioned": cfg.parallel.mpi_contact_mode == "distributed",
            "contact_master_faces": self.partition.global_faces,
            "contact_slaves": self.partition.global_slaves,
            "contact_query_batch": cfg.parallel.contact_query_batch,
            "contact_peer_window": cfg.parallel.contact_peer_window,
            "contact_balance_interval": cfg.parallel.contact_balance_interval,
            "contact_search_protocol": "sparse_peer_windows",
        }


@dataclass(frozen=True, slots=True)
class ReferenceGeometryChecks:
    """Successful reference checks, independent of temporary node numbers.

    Each key is (certificate kind, exact ordered float64 coordinate bytes).
    The policy retains the certificate callables and tolerances that proved
    those keys valid. Only the current topology's keys survive a rebuild;
    this is not a growing inventory of all past contact ghosts.
    """

    policy: tuple
    checked: frozenset[tuple[str, bytes]]

    def __deepcopy__(self, memo: dict[int, Any]) -> ReferenceGeometryChecks:
        # Immutable evidence is safe to share; the topology's publication
        # cell is copied separately by contact transactions and speculative
        # forks.
        return self


def reference_check_policy(
    cfg: Config, kernels: ContactKernels | None
) -> tuple[Callable[..., Any], ...]:
    """Return the independent reference checks and their tolerances."""
    native_checks = (
        ()
        if kernels is None or kernels.name == "python"
        else (
            kernels.hex_validity,
            kernels.wedge_validity,
            kernels.tet_validity,
            kernels.hex_certificate,
            kernels.wedge_certificate,
            kernels.tet_certificate,
            kernels.quad_face_validity,
            kernels.triangle_face_validity,
        )
    )
    return (
        hex_ref,
        wedge_ref,
        tet_ref,
        hex_validity,
        wedge_validity,
        tet_validity,
        _validity.hex_certificate,
        _validity.wedge_certificate,
        _validity.tet_certificate,
        quad_face_validity,
        triangle_face_validity,
        float(_validity.EPS_J),
        float(cfg.contact.quad_degeneracy_eps),
        *native_checks,
    )


def _completed_reference_validity(
    validity: Callable[..., Any],
    coordinates: npt.NDArray[np.float64],
    reference: npt.NDArray[np.float64],
    rows: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    verdict, minimum = validity(coordinates[rows], reference[rows])
    if np.any(verdict == 0):
        from imppy.contact.membership import complete_cell_certificate

        for row in np.flatnonzero(verdict == 0):
            verdict[row] = complete_cell_certificate(coordinates[rows[row]], reference[rows[row]])
    return verdict, minimum


def _reference_metrics_agree(
    coordinates: npt.NDArray[np.float64],
    reference: npt.NDArray[np.float64],
    vertices: int,
    kernels: ContactKernels,
    minimum0: npt.NDArray[np.float64],
    minimum1: npt.NDArray[np.float64],
) -> bool:
    """Compare unequal owner metrics using their own error enclosures.

    Each metric is a minimum of determinant Bernstein endpoints (a constant
    for TET). The minimum changes by at most the largest coefficient error,
    so two certified producers must differ by at most tau0 + tau1. This
    setup-only check supplies no positive-cell authority; the independent
    verdicts below still decide admission.
    """
    m0, m1 = np.asarray(minimum0), np.asarray(minimum1)
    if m0.shape != (len(coordinates),) or m1.shape != m0.shape:
        return False
    rows = np.flatnonzero(m0 != m1)
    name = {4: "tet_certificate", 6: "wedge_certificate", 8: "hex_certificate"}[vertices]
    X, ref = coordinates[rows], reference[rows]
    _, c0, tau0, _ = getattr(_validity, name)(X, ref)
    _, c1, tau1, _ = getattr(kernels, name)(X, ref)
    c0, c1, tau0, tau1 = (np.asarray(a) for a in (c0, c1, tau0, tau1))
    # A reserve belongs to the actual metric returned by that producer. A
    # changed/non-repeatable callback must not borrow another metric's
    # bound.
    if (
        any(a.shape != rows.shape for a in (c0, c1, tau0, tau1))
        or not np.array_equal(m0[rows], c0)
        or not np.array_equal(m1[rows], c1)
        or not all(np.all(np.isfinite(a)) for a in (c0, c1, tau0, tau1))
        or np.any(tau0 < np.finfo(float).tiny)
        or np.any(tau1 < np.finfo(float).tiny)
    ):
        return False
    # Exact binary64 decoding avoids inward rounding in the difference/sum,
    # including environments whose arithmetic flushes subnormal operands.
    from imppy.cpp._exact_binary64 import binary64

    return all(
        abs(binary64(a) - binary64(b)) <= binary64(t0) + binary64(t1)
        for a, b, t0, t1 in zip(c0, c1, tau0, tau1)
    )


def _check_reference_owner(
    coordinates: npt.NDArray[np.float64],
    reference: npt.NDArray[np.float64],
    rows: npt.NDArray[np.int64],
    vertices: int,
    tag: str,
    kernels: ContactKernels | None,
) -> None:
    """Require positive owners and agreeing independent implementations."""
    validity = hex_validity if vertices == 8 else wedge_validity if vertices == 6 else tet_validity
    verdict, minimum = _completed_reference_validity(validity, coordinates, reference, rows)
    if int((verdict != 1).sum()):
        raise RuntimeError(
            f"(VALIDITY) {int((verdict != 1).sum())} {tag} owner elements of {vertices} "
            "vertices do not certify valid in the reference configuration"
        )
    if kernels is not None and kernels.name != "python":
        validity = (
            kernels.hex_validity
            if vertices == 8
            else kernels.wedge_validity
            if vertices == 6
            else kernels.tet_validity
        )
        native_verdict, native_minimum = _completed_reference_validity(
            validity, coordinates, reference, rows
        )
        agree = np.array_equal(verdict, native_verdict)
        if agree and not np.array_equal(np.asarray(minimum), np.asarray(native_minimum)):
            agree = _reference_metrics_agree(
                coordinates[rows], reference[rows], vertices, kernels, minimum, native_minimum
            )
        if not agree:
            raise RuntimeError(
                f"(VALIDITY) the {kernels.name} certificate of the {tag} owner elements "
                f"of {vertices} vertices "
                f"disagrees with the reference on the reference configuration: REFUSING the kernels"
            )


def _check_reference_face(
    coordinates: npt.NDArray[np.float64],
    rows: npt.NDArray[np.int64],
    epsilon: float,
    kind: str,
    tag: str,
    kernels: ContactKernels | None,
) -> None:
    """Check one face batch, QUAD/TRI alike in checks and failure order."""
    validity = quad_face_validity if kind == "quad" else triangle_face_validity
    label = "quad" if kind == "quad" else "triangular"
    verdict = validity(coordinates[rows], epsilon)
    if int((verdict != 1).sum()):
        raise RuntimeError(
            f"(VALIDITY) {int((verdict != 1).sum())} {tag} {label} faces lack a "
            "regularity certificate in the reference configuration"
        )
    if kernels is not None and kernels.name != "python":
        validity = kernels.quad_face_validity if kind == "quad" else kernels.triangle_face_validity
        if not np.array_equal(verdict, validity(coordinates[rows], epsilon)):
            raise RuntimeError(
                f"(VALIDITY) the {kernels.name} regularity certificate of the {tag} "
                f"{label} faces disagrees with the "
                f"reference on the reference configuration: REFUSING the kernels"
            )


def prepare_reference_checks(
    static: dict[str, Any],
    topo: ContactTopology,
    coordinates: npt.NDArray[np.float64],
    epsilon: float,
    previous: ReferenceGeometryChecks | None,
    policy: tuple[Callable[..., Any], ...],
    kernels: ContactKernels | None,
) -> ReferenceGeometryChecks:
    """Fill a private static table; return evidence only after every check.

    Ordered coordinate bytes, rather than temporary node numbers, key
    reuse. Only the previous successful check supplies accepted keys;
    collecting a key here does not bypass a later check in this
    preparation. Owners are checked before QUAD faces, then TRI faces,
    plate before projectile.
    """
    accepted = (
        previous.checked if previous is not None and previous.policy == policy else frozenset()
    )
    checked = set()

    def unchecked_rows(kind: str, points: npt.ArrayLike) -> npt.NDArray[np.int64]:
        keys = [(kind, row.tobytes()) for row in np.asarray(points, dtype=np.float64)]
        checked.update(keys)
        return np.asarray([i for i, key in enumerate(keys) if key not in accepted], dtype=np.int64)

    # Connectivity comes from the owning volume cells, not face centroids.
    static["fwd_own_idx"], static["fwd_own_ptr"], static["fwd_own_cnt"] = topo.owner_plate[0]
    static["fwd_own_off"] = np.r_[0, np.cumsum(static["fwd_own_cnt"])]
    static["b_own_idx"], static["b_own_ptr"], static["b_own_cnt"] = topo.owner_bullet[0]
    static["b_own_off"] = np.r_[0, np.cumsum(static["b_own_cnt"])]
    group = owner_groups if kernels is None else kernels.owner_groups
    for tag in ("fwd", "b"):
        face_cell, count, groups = group(static[tag + "_own_idx"], static[tag + "_own_cnt"])
        static[tag + "_val_face_el"], static[tag + "_val_n_el"] = face_cell, count
        references = {}
        for nv, (ids, verts) in groups.items():
            points = coordinates[verts] if ids.size else np.zeros((0, nv, 3))
            sign = (hex_ref if nv == 8 else wedge_ref if nv == 6 else tet_ref)(points)
            references[nv] = (ids, verts, sign)
            new = unchecked_rows(f"owner{nv}", points)
            if new.size:
                _check_reference_owner(points, sign, new, nv, tag, kernels)
        static[tag + "_val_groups"] = references
        static[tag + "_val_first_face"] = np.unique(face_cell, return_index=True)[1].astype(
            np.int64
        )
        scales = np.empty(count)
        for ids, _, sign in references.values():
            scales[ids] = sign
        static[tag + "_val_reference"] = scales
    for tag, verts in (("fwd", static["fwd_quad_verts"]), ("b", static["b_quad_verts"])):
        points = coordinates[verts]
        new = unchecked_rows("quad", points)
        if new.size:
            _check_reference_face(points, new, epsilon, "quad", tag, kernels)
    for tag in ("fwd", "b"):
        verts = static.get(tag + "_tri_verts")
        if verts is None or not len(verts):
            continue
        points = coordinates[verts]
        new = unchecked_rows("triangle", points)
        if new.size:
            _check_reference_face(points, new, epsilon, "triangle", tag, kernels)
    return ReferenceGeometryChecks(policy, frozenset(checked))


def face_edge_neighbors(faces: Iterable[tuple[int, Sequence[int]]]) -> dict[int, set[int]]:
    """Map unique face IDs to fresh sets of faces sharing a complete edge.

    Each input is (face ID, cyclic integer-vertex loop). Keep the supplied
    face IDs and their insertion order; a shared vertex alone is
    insufficient. Callers retain body filtering, ring ordering and cache
    lifetimes.
    """
    edge_faces: dict[tuple[int, ...], list[int]]
    neighbors: dict[int, set[int]]
    neighbors, edge_faces = {}, {}
    for face, vertices in faces:
        neighbors[face] = set()
        count = len(vertices)
        for k in range(count):
            a, b = int(vertices[k]), int(vertices[(k + 1) % count])
            edge = (a, b) if a < b else (b, a)
            edge_faces.setdefault(edge, []).append(face)
    for sharing in edge_faces.values():
        for face in sharing:
            for other in sharing:
                if face != other:
                    neighbors[face].add(other)
    return neighbors


@dataclass(frozen=True, slots=True)
class ContactFaceConnectivity:
    """Packed ordered face loops in one local numbering, without geometry.

    Compact projections build these arrays while relabeling physical IDs.
    Search tables consume them directly instead of flattening the Python
    compatibility lists again. Replacing surface loops invalidates this
    data.
    """

    vertices: np.ndarray
    offsets: np.ndarray
    counts: np.ndarray

    @classmethod
    def from_loops(
        cls, loops: Sequence[Sequence[int]], lookup: dict[int, int] | None = None
    ) -> ContactFaceConnectivity:
        if not len(loops):
            return _EMPTY_FACE_CONNECTIVITY
        counts = np.fromiter(map(len, loops), dtype=np.int64, count=len(loops))
        offsets = np.empty(len(loops) + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        values: Iterable[int] = chain.from_iterable(loops)
        if lookup is not None:
            values = map(lookup.__getitem__, values)
        vertices = np.fromiter(values, dtype=np.int64, count=int(offsets[-1]))
        for array in (vertices, offsets, counts):
            array.flags.writeable = False
        return cls(vertices, offsets, counts)

    def loops(self) -> list[list[int]]:
        vertices, offsets = self.vertices.tolist(), self.offsets.tolist()
        return [vertices[a:b] for a, b in pairwise(offsets)]

    def search_indices(self) -> dict[str, npt.NDArray[np.int64]]:
        if not self.counts.size:
            return dict(_EMPTY_FACE_SEARCH_INDICES)
        tri = np.flatnonzero(self.counts == 3)
        quad = np.flatnonzero(self.counts == 4)
        quad_row = np.full(len(self.counts), -1, dtype=np.int64)
        quad_row[quad] = np.arange(len(quad), dtype=np.int64)
        return dict(
            tri_idx=tri,
            quad_idx=quad,
            other_idx=np.flatnonzero((self.counts != 3) & (self.counts != 4)),
            tri_verts=self.vertices[self.offsets[tri, None] + np.arange(3)],
            quad_verts=self.vertices[self.offsets[quad, None] + np.arange(4)],
            is_quad=self.counts == 4,
            quad_row=quad_row,
        )


# The unused contact direction has no numbering-dependent data. Share only
# immutable empty arrays, never a mutable table or a populated surface
# cache.
_EMPTY_FACE_CONNECTIVITY = ContactFaceConnectivity(
    np.frombuffer(b"", dtype=np.int64),
    np.frombuffer(bytes(8), dtype=np.int64),
    np.frombuffer(b"", dtype=np.int64),
)
_EMPTY_FACE_SEARCH_INDICES = dict(
    tri_idx=_EMPTY_FACE_CONNECTIVITY.vertices,
    quad_idx=_EMPTY_FACE_CONNECTIVITY.vertices,
    other_idx=_EMPTY_FACE_CONNECTIVITY.vertices,
    tri_verts=_EMPTY_FACE_CONNECTIVITY.vertices.reshape(0, 3),
    quad_verts=_EMPTY_FACE_CONNECTIVITY.vertices.reshape(0, 4),
    is_quad=np.frombuffer(b"", dtype=bool),
    quad_row=_EMPTY_FACE_CONNECTIVITY.vertices,
)


def surface_generation(topo: ContactTopology) -> int:
    """Physical surface generation for same-body change detection.

    Count removed faces, exposed faces and changes to physical feature
    surfaces. Compare with the generation stored beside previous
    coordinates; the value alone is not a continuation proof.
    """
    ev = getattr(topo, "surface_events", None) or {}
    return (
        int(ev.get("faces_removed", 0))
        + int(ev.get("faces_exposed", 0))
        + int(ev.get("physical_changes", 0))
    )


@dataclass(frozen=True, slots=True)
class ContactTopology:
    """Contact topology and its mutable active-surface view.

    Forward contact uses bullet slave nodes and plate master faces; reverse
    contact exchanges their roles. Both carry reference tributary areas and
    owner-element tables for activity and validity checks.

    The frozen container preserves field bindings, not deep immutability.
    When deletion is enabled, adjacency is fixed volume-face connectivity;
    nts.rebuild_eroded_surface updates face lists, owner tables, slave sets
    and reference measures in place or through their single-element cells.

    Ordering, neighbors and fast_static are lazy cells. Reference measures
    are fixed without deletion; with deletion, participating face shares
    determine each node's current reference measure. Owner triples contain
    concatenated vertex IDs, face indices and vertex counts, in mesh-local
    numbering.
    """

    # --- plate side: master faces in the forward direction, slaves in the
    # reverse
    master_el_verts: list[list[int]]  # selected plate exterior faces, vertex loops
    master_el_verts_ord: list  # CELL: the same faces, CCW-oriented outward
    master_neighbors: list  # CELL: 1-ring face adjacency
    master_ring_ordered: (
        list  # CELL: [face] + sorted(1-ring) per face, the tracked candidate order, frozen
    )
    fast_static: list[dict[str, Any] | None]  # CELL: lazy local search indices; owner geometry
    # additionally publishes validity tables after
    # reference certification. Search-only is not
    # owner-certificate evidence.
    plate_verts_arr: npt.NDArray[np.int64]  # plate vertex ids
    plate_slave_nodes: list[int]  # plate nodes driven in the reverse direction
    plate_slave_trib_area: dict  # plate slave node -> reference tributary area [m^2]
    A_ref_plate: npt.NDArray[
        np.float64
    ]  # (n_verts,) reference tributary area for slave eligibility and reporting
    owner_plate: list  # CELL: (idx, ptr, cnt) owner element of each plate face
    owner_el_plate: list  # CELL: (n_faces,) the owner ELEMENT id of each plate face (eligibility)

    # --- bullet side: slaves in the forward direction, masters in the
    # reverse --
    bullet_master_el_verts: list[list[int]]  # bullet faces the reverse direction searches;
    # EMPTY unless that direction searches
    bullet_surf_faces: list[list[int]]  # every bullet surface face, loop-oriented outward
    bullet_verts_all: set[int]
    bullet_verts_sorted: npt.NDArray[np.int64]
    slave_nodes: list[int]  # bullet surface nodes driven in the forward direction
    slave_trib_area: dict  # bullet slave node -> reference tributary area [m^2]
    A_ref_bullet: npt.NDArray[
        np.float64
    ]  # (n_verts,) reference tributary area for slave eligibility and reporting
    owner_bullet: list  # CELL: (idx, ptr, cnt) owner element of each bullet master face
    owner_el_bullet: list  # CELL: (n_faces,) the owner ELEMENT id of each bullet master face
    # CELL: (n_faces,) the owner ELEMENT id of each bullet SURFACE face
    # (the forward slaves' measure)
    owner_el_bsurf: list

    # Eroding-surface adjacency is absent unless elements can be deleted.
    adjacency: (
        FaceAdjacency | None
    )  # imppy/contact/surface.FaceAdjacency of the whole mesh, immutable
    # Slave entry tables: reference tributary shares, orientation and
    # current per-entry face normals and slave material/contact frames,
    # with participation updated for mutable cells.
    face_shares_plate: (
        list  # CELL: ShareTable of the plate master faces, the reverse slaves' measure
    )
    face_shares_bullet: (
        list  # CELL: the same for the bullet surface faces, the forward slaves' measure
    )
    master_keys_initial: (
        frozenset[tuple[int, ...]] | None
    )  # frozenset of the plate exterior face keys selected at setup
    surface_events: (
        dict  # counters: rebuilds, faces removed / exposed, pairs closed, energy released
    )
    reference_checks: list[ReferenceGeometryChecks | None] = field(default_factory=lambda: [None])
    # Optional packed forward/reverse loops, in this topology's numbering.
    # No current geometry, history, ownership agreement or validity
    # evidence.
    face_connectivity: list[ContactFaceConnectivity | None] = field(
        default_factory=lambda: [None, None]
    )
    # the forward slave zone as a frozenset of node ids
    # (contact.forward_slave_zone = 'tip'), re-applied to the rebuilt
    # bullet surface; None = every bullet surface node.
    forward_slave_zone_set: frozenset[int] | None = None
    # Reference-volume blocks, current positive-material stars, damping
    # times and orphan carried support.
    layer_stiffness: list = field(default_factory=lambda: [None])
    # Complete PHYSICAL boundary, independent of selectable contact faces.
    # Compact requesters receive owner feature evidence instead of
    # rebuilding a star from their incomplete search rings. None is only a
    # local fixture.
    feature_surfaces: list = field(default_factory=lambda: [None, None])
    # The surviving owner element of each physical loop, per body, stored
    # BESIDE the loops and replaced on the same line: they are derived from
    # the same physical_ids, so they change exactly when the loops do and
    # the cache invalidation that watches the loops covers both. A body
    # whose owners are unknown holds None and behaves as shared-feature
    # classification.
    feature_owners: list = field(default_factory=lambda: [None, None])
    feature_cache: dict[tuple[int, str], tuple[object, FeatureBinding, object]] = field(
        default_factory=dict
    )
    # CELL per body (0 the plate's reverse slaves, 1 the bullet's forward
    # slaves): the ORPHAN slave nodes kept in contact -- every cell
    # deleted, the mass retained (limits.orphan_node_policy 'retain')
    # -- node -> (A_last, k_last), the last live reference tributary area
    # and all-face layer stiffness, frozen at the rebuild that orphaned the
    # node (nts.rebuild_eroded_surface). A slave leaves contact only with
    # its mass.
    retained_slaves: list = field(default_factory=lambda: [{}, {}])
    # the reverse pass's master body's volume cells for the body-membership
    # admission: (element ids in mesh order -- the cell activity's index
    # --, vertex rows (k, 8; -1 padded), corner counts); built only when
    # the role has a reverse pass (plate_slave), None otherwise.
    reverse_cells: TopologyCells | None = None
    # the selected faces that are not lanes (eroded, floor, masked by
    # validity) are no blockers and no feature-normal contributors, and the
    # rim rule decides the side where the lane is not the nearest physical
    # face. False selects the distributed contract: every selected face
    # blocks because its halo carries no lane status. This required keyword
    # has no default: Each topology declares this contract: serial
    # closed-body setup uses True; compact distributed topology uses False
    # unless complete body geometry is supplied.
    one_body: bool = field(kw_only=True)


def master_cells_from_mesh(
    mesh: TopologyView, VOL: str, body_by_material: dict[str, int] | None = None, *, body: int = 1
) -> TopologyCells:
    """Return one body's volume cells: ids, vertex rows, corner counts."""
    _body_of = {"plate": 0, "bullet": 1} if body_by_material is None else body_by_material
    ids, rows, nvert = [], [], []
    for el in mesh.Elements(VOL):
        if _body_of.get(el.mat) != body:
            continue
        verts = [int(v.nr) for v in el.vertices]
        if len(verts) not in (4, 6, 8):
            raise RuntimeError(
                f"(MEMBERSHIP) element {el.nr} has {len(verts)} corners (4, 6 or 8 expected)"
            )
        ids.append(int(el.nr))
        rows.append(verts + [-1] * (8 - len(verts)))
        nvert.append(len(verts))
    return (
        np.asarray(ids, dtype=np.int64),
        np.asarray(rows, dtype=np.int64).reshape(-1, 8),
        np.asarray(nvert, dtype=np.int64),
    )


def require_nodal_contact(cfg: Config) -> None:
    """Require the supported volume-based nodal episode law."""
    c = cfg.contact
    if getattr(c, "kn_mode", None) != "nodal":
        raise ValueError("contact episodes require the supported volume-based nodal stiffness K_n")
    if (
        not c.overlap_offset
        or c.taumax
        or c.cap_mode != "off"
        or c.bipenalty
        or c.mass_penalty_time > 0.0
    ):
        raise ValueError(
            "the nodal contact law requires overlap_offset=true, taumax=false, cap_mode='off', "
            "bipenalty=false and mass_penalty_time=0"
        )


def law_coefficients(cfg: Config, setup: ContactSetup | None) -> tuple[float, ...]:
    """Return the unit numerical carrier: alpha=Kn; no area force cap."""
    require_nodal_contact(cfg)
    return 1.0, 0.0, float(cfg.contact.friction_penalty_factor), math.inf, 0.0


def native_law_parameters(
    cfg: Config, setup: ContactSetup, kernels: ContactKernels, *, one_body: bool | None = None
) -> dict[str, float]:
    """Return ordered law inputs shared by serial and distributed adapters.

    Serial caching and optional record admission remain with the adapters.
    ``one_body=None`` omits the distributed key.
    """
    kn, cn, kt, cap, tau = law_coefficients(cfg, setup)
    parameters = dict(
        kn=kn,
        cn=cn,
        kt=kt,
        cap=cap,
        mu=cfg.scenario.mu_fric,
        tau=tau,
        grace=cfg.contact.grace_transits * setup.h_contact / cfg.properties.c_wave,
        h=setup.h_contact,
        pen_warn=cfg.contact.pen_target_fraction,
        cbrt_eps=float(np.cbrt(np.finfo(float).eps)),
        use_tau=cfg.contact.taumax,
        spring_only=cfg.contact.friction_use_spring_only,
        geometry=cfg.distortion.corner_force or cfg.time.dt_composite,
        fric_debug=cfg.debug.fric_debug,
        threads=kernels.threads,
        reduction_block=np.getbufsize(),
    )
    if one_body is not None:
        parameters["one_body"] = one_body
    parameters["overlap_offset"] = True
    parameters["kn_mode"] = 3
    parameters["penalty_multiplier"] = nodal_penalty_multiplier(cfg, setup)
    return parameters


def build_contact_setup(
    cfg: Config,
    mesh: TopologyView,
    BND: str,
    h_min: float,
    *,
    reference: npt.NDArray[np.float64] | None = None,
    verbose: bool = True,
    volume_region: str | None = None,
) -> ContactSetup:
    """Derive the contact scalars from the mesh.

    The mesh supplies boundary/volume regions, reference stiffness and
    damping scales.
    """
    console = Console(cfg.output.console)
    require_nodal_contact(cfg)
    n_verts = mesh.nv
    ref = mesh.coordinates if reference is None else reference
    VOL = mesh.volume_region if volume_region is None else volume_region
    plate_vertices = {
        int(v.nr)
        for el in mesh.Elements(VOL)
        if el.mat in cfg.target_materials
        for v in el.vertices
    }

    # h_contact: shortest edge on the plate bottom face, floored at h_min.
    if not np.isfinite(h_min) or h_min <= 0:
        raise ValueError("contact scale requires a positive finite h_min")
    z_tolerance = 1e-3 * h_min

    bot_edges = set()
    for sel in mesh.Elements(BND):
        verts_nr = [v.nr for v in sel.vertices]
        if all(v in plate_vertices and abs(ref[v][2]) < z_tolerance for v in verts_nr):
            for i_e in range(len(verts_nr)):
                for j_e in range(i_e + 1, len(verts_nr)):
                    vi, vj = verts_nr[i_e], verts_nr[j_e]
                    if (vi, vj) not in bot_edges and (vj, vi) not in bot_edges:
                        bot_edges.add((vi, vj))
    if not bot_edges:
        raise ValueError(
            "contact scale requires plate-bottom boundary faces at z=0 in SI metres; no "
            "h_min fallback"
        )
    min_bot_edge: float = np.float64(min(np.linalg.norm(ref[vi] - ref[vj]) for vi, vj in bot_edges))
    h_contact = max(min_bot_edge, h_min)
    if verbose:
        console.write(
            f"Contact h_contact={h_contact * 1e3:.3f} mm (plate bottom min edge), "
            f"h_min={h_min * 1e3:.3f} mm",
            detail=True,
        )

    c, sc = cfg.contact, cfg.scenario
    kn, cn, kt, sigma_cap, tau_max = law_coefficients(cfg, None)
    if verbose:
        console.write(
            f"Nodal contact: beta={c.kn_beta}, frozen K_n [N/m] from unique reference "
            "volume-element "
            f"elastic diagonal blocks; mu_fric={sc.mu_fric}, K_t/K_n={c.friction_penalty_factor}",
            detail=True,
        )
        console.write(
            "  Normal potential: E=1/2 K_n p_eff^2; damping: c_n=tau_reference_layer K_n [N s/m]. "
            "Area and force/area are reference boundary-tributary proxies.",
            detail=True,
        )
    # Resolve the direction before constructing source and target surfaces.
    # Nodal contact uses one owning direction, validated by configuration.
    role = role_resolve(c.role)
    if role == "both":
        # (nodal penalty reference) one slave direction per run: both
        # directions in one native step are not qualified
        raise ValueError(
            "nodal contact runs one slave direction per run (bullet_slave or plate_slave); "
            "role 'both' is not qualified"
        )
    forward_pass = role == "bullet_slave"
    reverse_pass = role == "plate_slave"
    # Opposite-role overlap diagnostic (validation tooling only,
    # debug.opposite_overlap): the unselected direction searches force-free
    # and reports the overlaps it would have seen. Off by default: the
    # second search and the structures it alone needs are not built on
    # production runs. Raw opposite overlap includes the ordinary penalty
    # overlap the selected role already carries; it is evidence, not a leak
    # measure and not a stability reason.
    opposite_diag = bool(cfg.debug.opposite_overlap)

    return ContactSetup(
        n_verts=n_verts,
        ref_coords=ref,
        h_min=h_min,
        h_contact=h_contact,
        d_kin=h_contact,
        sigma_cap=sigma_cap,
        tau_max=tau_max,
        kn=kn,
        cn=cn,
        kt=kt,
        role=role,
        forward_pass=forward_pass,
        reverse_pass=reverse_pass,
        forward_search=(forward_pass or opposite_diag),
        reverse_search=(reverse_pass or opposite_diag),
        opposite_diag=opposite_diag,
    )


# -------------------------------------------------------------------------
# Contact topology
# -------------------------------------------------------------------------


def face_adjacency_from_mesh(
    mesh: TopologyView,
    VOL: str,
    ref_coords: npt.NDArray[np.float64],
    *,
    body_by_material: dict[str, int] | None = None,
) -> FaceAdjacency:
    """Walk the mesh once for surface.build_face_adjacency."""
    _body_of = {"plate": 0, "bullet": 1} if body_by_material is None else body_by_material
    el_verts: list[list[int]]
    el_verts, el_body = [], []
    for el in mesh.Elements(VOL):
        if el.nr != len(el_verts):
            raise RuntimeError(
                "(ERODING SURFACE) volume element numbering is not the enumeration order"
            )
        if el.mat not in _body_of:
            raise RuntimeError(
                f"(ERODING SURFACE) element {el.nr} has unmapped material {el.mat!r}"
            )
        el_verts.append([int(v.nr) for v in el.vertices])
        el_body.append(_body_of[el.mat])
    face_vertices, face_elements = [], []
    for fn in mesh.faces:
        face_vertices.append([int(v.nr) for v in fn.vertices])
        face_elements.append([int(e.nr) for e in fn.elements])
    return build_face_adjacency(
        face_vertices, face_elements, el_verts, np.asarray(el_body, dtype=np.int64), ref_coords
    )


def target_boundary_faces(
    mesh: TopologyView,
    BND: str,
    VOL: str,
    target_materials: tuple[str, ...],
    *,
    surf_all: bool,
    ref_coords: npt.NDArray[np.float64] | None = None,
    z_tol: float | None = None,
) -> tuple[set[int], list[list[Any]], list[list[Any]]]:
    """Select target-face metadata for contact and GP partition classes.

    Preserve boundary enumeration and target-vertex membership order. The
    length-scale-dependent surf_all=False path remains contact setup's job.
    """
    target_vertices = set()
    for el in mesh.Elements(VOL):
        if el.mat in target_materials:
            for vertex in el.vertices:
                target_vertices.add(vertex.nr)
    master, physical = [], []
    for face in mesh.Elements(BND):
        vertices = [vertex.nr for vertex in face.vertices]
        if not all(vertex in target_vertices for vertex in vertices):
            continue
        physical.append(vertices)
        if not surf_all:
            if ref_coords is None or z_tol is None:
                raise ValueError("selecting bottom faces requires coordinates and a z tolerance")
            if not all(abs(ref_coords[vertex, 2]) < z_tol for vertex in vertices):
                continue
        master.append(vertices)
    return target_vertices, master, physical


def build_contact_topology(
    cfg: Config,
    mesh: TopologyView,
    BND: str,
    VOL: str,
    ref_coords: npt.NDArray[np.float64],
    bullet_mass_idx: npt.NDArray[np.int64],
    *,
    setup: ContactSetup,
) -> ContactTopology:
    """Assemble the static contact topology from the mesh.

    Runs AFTER build_contact_setup because it needs that setup's ref_coords
    and its resolved role (which direction searches decides whether the
    bullet master faces are built at all), and build_contact_setup runs
    first because the penalty stiffness needs a boundary scan the face sets
    do not. That ordering is why the two are separate objects.

    Full console output includes slave counts, tributary-area ranges and
    the selected role. The FEniCSx adapters in imppy/contact/contact.py
    call this during serial setup or distributed topology preparation.
    """
    console = Console(cfg.output.console)
    _bullet_verts_all = set(bullet_mass_idx.tolist())
    # Sorted index array for vectorized per-step body bounds and support
    # lookups.
    _bullet_verts_sorted = np.array(sorted(_bullet_verts_all), dtype=np.int64)

    # Collect all boundary face vertices
    _bnd_verts = set()
    for sel in mesh.Elements(BND):
        for v in sel.vertices:
            _bnd_verts.add(v.nr)

    # Slave nodes = bullet vertices that are on the mesh boundary
    slave_nodes = sorted(_bullet_verts_all & _bnd_verts)
    console.write(f"Contact: {len(slave_nodes)} slave nodes on bullet surface", detail=True)
    # Debug: z-range of slave nodes
    _slave_z = [ref_coords[n, 2] for n in slave_nodes]
    if _slave_z:  # a rank of the distributed mesh may hold no bullet surface at all
        console.write(f"  slave z-range: [{min(_slave_z):.6f}, {max(_slave_z):.6f}]", detail=True)

    # Compute tributary area for each slave node from the bullet surface
    # triangulation. For each boundary face on the bullet surface,
    # distribute its area equally to its vertices.
    _slave_node_set = set(slave_nodes)
    _bullet_surf_faces = []  # bullet surface faces, mesh order
    for sel in mesh.Elements(BND):
        verts_nr = [v.nr for v in sel.vertices]
        # Check this face belongs to bullet surface (all vertices are
        # bullet boundary vertices)
        if not all(v in _slave_node_set for v in verts_nr):
            continue
        _bullet_surf_faces.append(verts_nr)
    _face_by_vset = {frozenset(int(v.nr) for v in face.vertices): face for face in mesh.faces}
    _n_bloop_rev = 0
    _bsurf_centre = np.zeros((len(_bullet_surf_faces), 3))  # the owner centroids: the normals' sign
    for _k, _f in enumerate(_bullet_surf_faces):
        _face = _face_by_vset.get(frozenset(_f))
        _owners = list(_face.elements) if _face is not None else []
        if len(_owners) != 1:
            raise RuntimeError(
                "bullet reference orientation requires exactly one owning volume per face"
            )
        _bcr_ref = ref_coords[[int(v.nr) for v in mesh[_owners[0]].vertices]].mean(axis=0)
        _bsurf_centre[_k] = _bcr_ref
        _pts = ref_coords[_f]
        _nv = polygon_normal_newell(_pts)
        if float(np.dot(_nv, _pts.mean(axis=0) - _bcr_ref)) < 0.0:
            _bullet_surf_faces[_k] = list(reversed(list(_f)))
            _n_bloop_rev += 1
    # the entries' outward normals: the loops are oriented above (a flip
    # here raises)
    _shares_bullet = face_share_arrays(
        _bullet_surf_faces, ref_coords, owner_centre=_bsurf_centre, oriented=True, immutable=True
    )
    _A_ref_bullet, _ = slave_measure(
        _shares_bullet, np.ones(len(_bullet_surf_faces)), 0.0, len(ref_coords)
    )
    _slave_trib_area = {n: float(_A_ref_bullet[n]) for n in slave_nodes}
    # restrict the forward slaves to the flat tip face when asked
    _forward_zone_set = None
    if str(cfg.contact.forward_slave_zone).strip().lower() == "tip":
        _zone0 = cfg.geometry.bullets_zones[0]
        _tip_nodes = flat_tip_nodes(
            ref_coords, slave_nodes, cfg.geometry.tip_r, axis_xy=(float(_zone0.x), float(_zone0.y))
        )
        if not _tip_nodes:
            raise RuntimeError(
                "contact.forward_slave_zone=tip: no bullet surface node lies on the tip "
                "plane within tip_r"
            )
        _forward_zone_set = frozenset(int(n) for n in _tip_nodes)
        _n_all_slaves = len(slave_nodes)
        slave_nodes = sorted(_forward_zone_set)
        _slave_trib_area = {n: _slave_trib_area[n] for n in slave_nodes}
        _keep = np.zeros(len(ref_coords), dtype=bool)
        _keep[slave_nodes] = True
        _A_ref_bullet = np.where(_keep, _A_ref_bullet, 0.0)
        _slave_node_set = set(slave_nodes)
        print(
            "[contact zone] forward slaves restricted to the flat tip face: "
            f"{len(slave_nodes)} of {_n_all_slaves} "
            "bullet surface nodes (tip plane "
            f"z={max(ref_coords[n, 2] for n in slave_nodes):.6f} m, "
            f"tip_r={cfg.geometry.tip_r:.2e} m); "
            f"the plate pass owns the rest of the interface"
        )
    _slave_area_arr = np.array([_slave_trib_area[n] for n in slave_nodes])
    if _slave_area_arr.size:  # as above
        console.write(
            f"  slave tributary area: min={np.min(_slave_area_arr):.6e}, "
            f"max={np.max(_slave_area_arr):.6e}, total={np.sum(_slave_area_arr):.6e}",
            detail=True,
        )

    # The partition's contact-face class uses this same metadata selection.
    _z_tol = 1e-3 * setup.h_min
    _plate_verts_all, master_el_verts, physical_plate_faces = target_boundary_faces(
        mesh,
        BND,
        VOL,
        cfg.target_materials,
        surf_all=cfg.contact.surf_all,
        ref_coords=ref_coords,
        z_tol=_z_tol,
    )
    # Reference plate membership; face orientation uses individual cell
    # owners.
    _plate_verts_arr = (
        np.array(sorted(_plate_verts_all), dtype=int)
        if _plate_verts_all
        else np.array([], dtype=int)
    )
    if _plate_verts_all and not master_el_verts:
        raise ValueError("contact surface selection contains no plate boundary faces")
    console.write(
        f"Contact: {len(master_el_verts)} master surface elements on plate exterior "
        f"(SURF_ALL={cfg.contact.surf_all})",
        detail=True,
    )
    _m3 = sum(1 for v in master_el_verts if len(v) == 3)
    _m4 = sum(1 for v in master_el_verts if len(v) == 4)
    if _m3 or _m4:
        console.write(f"  selected plate faces: tri={_m3}, quad={_m4}", detail=True)

    # Built once by ensure_master_contact_cache(). Cells, because that
    # builder is the only code that REBINDS them: the ordering needs
    # reference coordinates and the owning volume's outward winding;
    # fast_static is derived from it.
    master_el_verts_ord = [None]  # list[list[int]]: CCW-ordered master faces
    master_neighbors = [None]  # list[set[int]]: 1-ring face adjacency
    master_ring_ordered = [None]  # list[list[int]]: the frozen tracked order

    # ---- Reverse direction: selected plate-surface nodes -> bullet
    # surface ---- Plate slave nodes are the unique vertices of the
    # selected master faces. Always enumerated: the disjointness check and
    # the reference measure need them whichever direction carries the law.
    plate_slave_nodes = sorted(set(v for verts in master_el_verts for v in verts))
    console.write(
        f"Contact reverse pass: {len(plate_slave_nodes)} plate slave nodes on selected exterior",
        detail=True,
    )

    # Plate slave tributary area from the selected master faces.
    _shares_plate = face_share_arrays(master_el_verts, ref_coords, immutable=True)
    _A_ref_plate, _ = slave_measure(
        _shares_plate, np.ones(len(master_el_verts)), 0.0, len(ref_coords)
    )
    _plate_slave_trib_area = {n: float(_A_ref_plate[n]) for n in plate_slave_nodes}
    _plate_slave_area_arr = np.array([_plate_slave_trib_area[n] for n in plate_slave_nodes])
    _A_mean_bullet = float(np.mean(_slave_area_arr)) if _slave_area_arr.size else float("nan")
    _A_mean_plate = (
        float(np.mean(_plate_slave_area_arr)) if _plate_slave_area_arr.size else float("nan")
    )
    console.write(
        f"Contact role: {setup.role} (config {cfg.contact.role}; bounded contactor "
        "against extended target; "
        f"mean reference tributary area bullet {_A_mean_bullet:.3e} m^2, plate "
        f"{_A_mean_plate:.3e} m^2, informational)",
        detail=True,
    )
    # Reference tributary areas below are reporting/support data; they
    # never reweight a loaded spring. One set of persistent contact state
    # serves whichever role is selected; it is keyed by node id, so the two
    # candidate slave populations must be disjoint (they are: one body
    # each). A RuntimeError, not an assert: the check must survive python
    # -O.
    role_nodes_disjoint(slave_nodes, plate_slave_nodes)
    if _plate_slave_area_arr.size:
        console.write(
            f"  plate slave tributary area: min={np.min(_plate_slave_area_arr):.6e}, "
            f"max={np.max(_plate_slave_area_arr):.6e}, "
            f"total={np.sum(_plate_slave_area_arr):.6e}",
            detail=True,
        )

    # Bullet master faces: ONE enumeration, derived from the oriented
    # bullet surface faces below (never a parallel list), and only when the
    # reverse direction searches (the plate_slave role or the
    # opposite-overlap diagnostic).
    bullet_master_el_verts = []

    # Orient about the owning volume, as on the target. The centroid of a
    # disconnected projectile population can lie outside every projectile.
    # Freeze these reference loops; current centroids are diagnostics only.
    for i, face in enumerate(physical_plate_faces):
        owners = list(_face_by_vset[frozenset(face)].elements)
        if len(owners) != 1:
            raise RuntimeError("physical plate boundary requires one owning volume")
        center = ref_coords[[int(v.nr) for v in mesh[owners[0]].vertices]].mean(axis=0)
        points = ref_coords[face]
        if float(np.dot(polygon_normal_newell(points), points.mean(axis=0) - center)) < 0:
            physical_plate_faces[i] = list(reversed(face))
    console.write(
        f"[ORIENT-B] {_n_bloop_rev} of {len(_bullet_surf_faces)} bullet face loops "
        "reversed at reference",
        detail=True,
    )
    if setup.reverse_search:
        bullet_master_el_verts = [list(_f) for _f in _bullet_surf_faces]
    reverse_note = (
        "searched"
        if setup.reverse_search
        else "not built: bullet_slave role, opposite diagnostic off"
    )
    console.write(
        f"Contact reverse direction: {len(bullet_master_el_verts)} bullet master faces "
        f"({reverse_note})",
        detail=True,
    )

    # (INVERSION) The volume element that owns each contact face, from the
    # mesh topology: a boundary face has exactly one adjacent volume
    # element. Keyed by the vertex SET, so the loop orientation applied
    # later by ensure_master_contact_cache does not matter and the face
    # order is the list order. Its current centroid gives the per-face
    # outward cross-check; the validity certificate (imppy/fem/validity.py)
    # runs on the same elements, grouped by vertex count in the solver's
    # static cache.
    def _owner_arrays(
        face_lists: list[list[int]], what: str
    ) -> tuple[tuple[npt.NDArray[np.int64], ...], npt.NDArray[np.int64]]:
        # EXACTLY ONE owning volume element per face, or the topology is
        # malformed and refused before it is constructed:
        # a face without an owner would carry the sentinel -1 into the
        # activity lookups (the last element's activity, silently), a face
        # with two owners is interior. All three collections are checked.
        idx, ptr, cnt, el = [], [], [], []
        _bad = 0
        for _i, _verts in enumerate(face_lists):
            _fn = _face_by_vset.get(frozenset(int(_v) for _v in _verts))
            _els = list(_fn.elements) if _fn is not None else []
            if len(_els) != 1:
                _bad += 1
                continue
            _own = [int(_v.nr) for _v in mesh[_els[0]].vertices]
            el.append(int(_els[0].nr))
            cnt.append(len(_own))
            for _v in _own:
                idx.append(_v)
                ptr.append(_i)
        if _bad:
            raise RuntimeError(
                f"(INVERSION) {_bad} of {len(face_lists)} {what} faces do not have exactly one "
                "owning volume element in the mesh topology"
            )
        return (
            (
                np.asarray(idx, dtype=np.int64),
                np.asarray(ptr, dtype=np.int64),
                np.asarray(cnt, dtype=np.int64),
            ),
            np.asarray(el, dtype=np.int64),
        )

    owner_plate, owner_el_plate = _owner_arrays(master_el_verts, "plate master")
    # the plate entries' outward normals: the RAW loops keep their order
    # and share bits (the node measure above is unchanged); each normal's
    # sign by its owner element's centroid (ensure_master_contact_cache)
    _shares_plate = face_share_arrays(
        master_el_verts,
        ref_coords,
        owner_centre=owner_centres(owner_plate, ref_coords, len(master_el_verts)),
        immutable=True,
    )
    owner_bullet, owner_el_bullet = _owner_arrays(bullet_master_el_verts, "bullet master")
    if setup.reverse_search:
        owner_el_bsurf = owner_el_bullet.copy()
        _bsurf_owner = owner_bullet  # the reverse masters ARE the bullet surface faces
    else:
        _bsurf_owner, owner_el_bsurf = _owner_arrays(_bullet_surf_faces, "bullet surface")
    # Every volume element contributes once to the reference diagonal
    # blocks.
    _targets = set(cfg.target_materials)
    _el_lists, _el_lam, _el_mu = [], [], []
    for _e in mesh.Elements(VOL):
        _card = cfg.properties.plate if _e.mat in _targets else cfg.properties.bullet
        _el_lists.append([int(_v.nr) for _v in _e.vertices])
        _el_lam.append(_card.lam)
        _el_mu.append(_card.mu)
    _elements = element_blocks_table(
        _el_lists, _el_lam, _el_mu, ref_coords, np.asarray(ref_coords).shape[0]
    )
    _layer = contact_layer_stiffness(
        cfg,
        master_el_verts,
        owner_plate,
        _bullet_surf_faces,
        _bsurf_owner,
        ref_coords,
        elements=_elements,
    )

    # The immutable volume-face adjacency of both bodies, interior faces
    # included, when elements can be deleted: the active view is rebuilt
    # from it on deletion events. Every element must be a plate or bullet
    # cell, every face must belong to one body, and the selected master
    # faces must be found among the exterior faces.
    adjacency = None
    master_keys_initial = None
    if cfg.active_cells_mutable:
        adjacency = face_adjacency_from_mesh(
            mesh, VOL, ref_coords, body_by_material=cfg.body_by_material
        )
        master_keys_initial = frozenset(
            tuple(sorted(int(v) for v in verts)) for verts in master_el_verts
        )
        _missing = [k for k in master_keys_initial if k not in adjacency.key_index]
        if _missing:
            raise RuntimeError(
                f"(ERODING SURFACE) {len(_missing)} selected master faces are not faces "
                "of the mesh adjacency"
            )
        _interior = [
            k for k in master_keys_initial if adjacency.owners[adjacency.key_index[k], 1] >= 0
        ]
        if _interior:
            raise RuntimeError(
                f"(ERODING SURFACE) {len(_interior)} selected master faces are interior faces"
            )
        print(
            f"[ERODING SURFACE] adjacency built: {adjacency.n_faces} faces of "
            f"{adjacency.n_el} elements, "
            f"{int((adjacency.owners[:, 1] >= 0).sum())} interior; "
            f"{len(master_keys_initial)} selected exterior faces"
        )

    return ContactTopology(
        # the serial topology carries the one-body evidence (lanes, shadow,
        # rim rule)
        one_body=True,
        feature_surfaces=[
            tuple(map(tuple, physical_plate_faces)),
            tuple(map(tuple, _bullet_surf_faces)),
        ],
        fast_static=[None],
        master_el_verts=master_el_verts,
        master_el_verts_ord=master_el_verts_ord,
        master_neighbors=master_neighbors,
        master_ring_ordered=master_ring_ordered,
        plate_verts_arr=_plate_verts_arr,
        plate_slave_nodes=plate_slave_nodes,
        plate_slave_trib_area=_plate_slave_trib_area,
        A_ref_plate=_A_ref_plate,
        owner_plate=[owner_plate],
        owner_el_plate=[owner_el_plate],
        bullet_master_el_verts=bullet_master_el_verts,
        bullet_surf_faces=_bullet_surf_faces,
        bullet_verts_all=_bullet_verts_all,
        bullet_verts_sorted=_bullet_verts_sorted,
        slave_nodes=slave_nodes,
        slave_trib_area=_slave_trib_area,
        A_ref_bullet=_A_ref_bullet,
        owner_bullet=[owner_bullet],
        owner_el_bullet=[owner_el_bullet],
        owner_el_bsurf=[owner_el_bsurf],
        adjacency=adjacency,
        master_keys_initial=master_keys_initial,
        face_shares_plate=[_shares_plate],
        face_shares_bullet=[_shares_bullet],
        surface_events={
            "rebuilds": 0,
            "faces_removed": 0,
            "faces_exposed": 0,
            "physical_changes": 0,
            "pairs_closed": 0,
            "keys_remapped": 0,
            "released_E": 0.0,
            "released_Et": 0.0,
            "orphan_nodes_in_contact": 0,  # a gauge: the orphan slaves kept in contact now
            # Serial surface transactions update this dictionary;
            # the MPI engine keeps its own surface_events copy.
        },
        reverse_cells=(
            master_cells_from_mesh(mesh, VOL, cfg.body_by_material, body=1)
            if role_resolve(cfg.contact.role) in ("plate_slave", "both")
            else None
        ),
        forward_slave_zone_set=_forward_zone_set,
        layer_stiffness=[_layer],
    )


def nodal_penalty_multiplier(cfg: Config, setup: ContactSetup) -> float:
    """Return the reference-stiffness multiplier with the pass weight."""
    c = cfg.contact
    role = (
        "both"
        if (setup.forward_pass and setup.reverse_pass)
        else ("bullet_slave" if setup.forward_pass else "plate_slave")
    )
    return float(c.kn_beta) * pass_weight(
        role, partitioned=str(c.forward_slave_zone).strip().lower() == "tip"
    )


def _nodal_series_stiffness(
    K_s: float, master_stiffness_per_area: float, A_s: float, beta: float, *, retained: bool = False
) -> float:
    """Return series stiffness [N/m] from K_s, master stiffness/area, A_s.

    Inputs must be positive and finite. Preserve ordinary grouping; scale
    exceptional products.
    """
    tiny = 2.2250738585072014e-308  # smallest normal binary64
    if retained:
        K_m = master_stiffness_per_area * A_s
        numerator, denominator = K_s * K_m, K_s + K_m
        unscaled = numerator / denominator
        value = beta * unscaled
        ordinary = (
            K_s,
            master_stiffness_per_area,
            A_s,
            beta,
            K_m,
            numerator,
            denominator,
            unscaled,
            value,
        )
    else:
        numerator, slave_stiffness_per_area = (K_s * master_stiffness_per_area, K_s / A_s)
        denominator = slave_stiffness_per_area + master_stiffness_per_area
        unscaled = numerator / denominator
        value = beta * unscaled
        ordinary = (
            K_s,
            master_stiffness_per_area,
            A_s,
            beta,
            numerator,
            slave_stiffness_per_area,
            denominator,
            unscaled,
            value,
        )
    if all(math.isfinite(v) and v >= tiny for v in ordinary):
        return value

    # series(K_s, master_stiffness_per_area*A_s) = smaller/(1
    # + smaller/larger). Keep master_stiffness_per_area*A_s and
    # beta*smaller as mantissas/exponents until the final ldexp: either
    # intermediate can leave binary64 while the result is finite.
    ms, es = math.frexp(K_s)
    mr, er = math.frexp(master_stiffness_per_area)
    ma, ea = math.frexp(A_s)
    mm, em = math.frexp(mr * ma)
    em += er + ea
    if es < em or (es == em and ms <= mm):
        lo, elo, hi, ehi = ms, es, mm, em
    else:
        lo, elo, hi, ehi = mm, em, ms, es
    ratio = math.ldexp(lo / hi, elo - ehi)
    mb, eb = math.frexp(beta)
    try:
        return math.ldexp((lo * mb) / (1.0 + ratio), elo + eb)
    except OverflowError:
        return math.inf


def nodal_pair_stiffness(
    cfg: Config,
    setup: ContactSetup,
    layer: LayerStiffness,
    reverse: bool,
    slave: int,
    face: int,
    scale: tuple[float, ...] | None = None,
) -> float:
    """Return a node/opposing-body episode's frozen nodal penalty [N/m].

    Read at the episode's admission only:
        K_n = (kn_beta x pass weight) K_0,
        K_0 = K_s rho_m / (K_s / A_s + rho_m) = series(K_s, rho_m A_s),
    `scale` = (K_s, A_s, rho_m) of law.nodal_contact_scale: K_s the slave
    node's elastic nodal diagonal stiffness along the contact direction
    over its UNIQUE active incident volume elements, A_s their
    cross-sections normal to it, rho_m the master face's owner element's
    diagonal stiffness per cross-section -- a representative numerical
    scale, nondegenerate for any direction of a supported node (no
    vanishing projection; physical element anisotropy may still change the
    directional scale).

    Regular hexahedral interface of cubes: 4 : 2 : 1 at interior / edge
    / corner nodes (the tributary ratios). For cubes of side a, D_zz
    = a(M+2mu)/9 per incident cell, A_s = k a^2 and rho_m
    = (M_m+2mu_m)/(9a). Therefore K_0 = (k a/9) series(M_s+2mu_s,
    M_m+2mu_m), with k=4,2,1 at interior, edge and corner nodes
    respectively (M=lambda+2mu). `scale` None (a retained orphan: no
    elements) reads the carried reference K_s and A_s with the master
    face's layer stiffness per unit area. The code names rho_m
    `master_stiffness_per_area` [N/m^3]; it is not material mass density.
    """
    if scale is None:
        node_stiffness = layer.plate_K if reverse else layer.bullet_K
        area = layer.plate_A if reverse else layer.bullet_A
        if node_stiffness is None or area is None:
            raise ValueError("retained nodal contact requires reference stiffness and area")
        K_s = float(node_stiffness[slave])
        master_stiffness_per_area = float(
            (layer.bullet_face if reverse else layer.plate_face)[face]
        )
        A_s = float(area[slave])
    else:
        K_s, A_s, master_stiffness_per_area = float(scale[0]), float(scale[1]), float(scale[2])
    if not all(math.isfinite(v) and v > 0.0 for v in (K_s, A_s, master_stiffness_per_area)):
        if scale is None:
            raise ValueError("nodal contact: the admitted pair has no finite positive stiffness")
        raise ValueError(
            "nodal contact: the admitted pair needs finite positive volume-element support"
        )
    stiffness = _nodal_series_stiffness(
        K_s,
        master_stiffness_per_area,
        A_s,
        nodal_penalty_multiplier(cfg, setup),
        retained=scale is None,
    )
    if not math.isfinite(stiffness) or stiffness <= 0.0:
        raise ValueError("nodal contact: the admitted pair has no finite positive stiffness")
    return stiffness


def _nodal_damping_values(
    mass_density: float, modulus: float, zeta: float, nodal_stiffness_per_area: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Evaluate 2*zeta*sqrt(rho*modulus)/k from original positive factors.

    Normal arithmetic keeps the established grouping. Exceptional products
    or quotients use bounded mantissas, with only the final result restored
    to its physical exponent. Here rho is material mass density [kg/m^3]
    and k is nodal layer stiffness per unit area [N/m^3]. Zero k denotes
    absent surface support; the result is a damping time factor [s].
    """
    zeta = float(zeta)
    k = np.asarray(nodal_stiffness_per_area, dtype=float)
    if k.ndim != 1 or not math.isfinite(zeta) or not 0.0 <= zeta <= 1.0:
        raise ValueError(
            "contact damping requires a one-dimensional layer and finite ratio in [0, 1]"
        )
    result = np.zeros_like(k)
    if zeta == 0.0:
        return result
    mass_density, modulus = float(mass_density), float(modulus)
    if (
        not all(math.isfinite(v) and v > 0.0 for v in (mass_density, modulus))
        or not np.all(np.isfinite(k))
        or np.any(k < 0.0)
    ):
        raise ValueError(
            "contact damping requires positive finite material scales and nonnegative finite layers"
        )
    active = k > 0.0
    if not np.any(active):
        return result
    product = mass_density * modulus
    doubled = 2.0 * zeta
    root = math.sqrt(product)
    coefficient = doubled * root
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        np.divide(coefficient, k, out=result, where=active)
    tiny = np.finfo(float).tiny
    ordinary = all(
        math.isfinite(v) and v >= tiny
        for v in (mass_density, modulus, zeta, product, doubled, root, coefficient)
    )
    exceptional = (
        active & ((k < tiny) | (result < tiny) | ~np.isfinite(result)) if ordinary else active
    )
    if np.any(exceptional):
        mr, er = math.frexp(mass_density)
        mm, em = math.frexp(modulus)
        mz, ez = math.frexp(zeta)
        exponent, odd = divmod(er + em, 2)
        numerator = (2.0 * mz) * math.sqrt(math.ldexp(mr * mm, odd))
        for index in np.flatnonzero(exceptional):
            mk, ek = math.frexp(float(k[index]))
            try:
                value = math.ldexp(numerator / mk, exponent + ez - ek)
            except OverflowError:
                value = math.inf
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(
                    "contact damping has no finite positive represented coefficient on "
                    "active support"
                )
            result[index] = value
    return result


def nodal_damping_times(
    cfg: Config, plate_node: npt.NDArray[np.float64], bullet_node: npt.NDArray[np.float64]
) -> list[npt.NDArray[np.float64]]:
    """Return per node the normal damping time tau = 2 zeta h / c [s].

    tau = 2 zeta h / c, the slave material's wave transit time over the
    node's layer thickness h = M / k_node (k_node the nodal layer stiffness
    per unit area [N/m^3]), c = sqrt(M / rho); 0 where k_node is 0.
    c_n = tau K_n [N s/m], linear in K_n so a pass weight enters it once,
    as it enters the potential, the force and the tangent.

    The actual ratio of a pair is c_n / (2 sqrt(K_n m_red)): with K_n = M
    A / (2 h) it is zeta against the slave layer mass rho A h / 2 (two
    identical layers, m_red = m_s / 2), zeta / sqrt(2) against the slave
    layer mass rho A h. Invariant between rebuilds: cached in the layer.
    """
    zeta = float(cfg.contact.damping_ratio)
    if zeta == 0.0:
        return [_nodal_damping_values(1.0, 1.0, zeta, k) for k in (plate_node, bullet_node)]
    out = []
    for card, k in ((cfg.properties.plate, plate_node), (cfg.properties.bullet, bullet_node)):
        out.append(_nodal_damping_values(card.rho, card.lam + 2.0 * card.mu, zeta, k))
    return out


def nodal_damping_time(cfg: Config, layer: LayerStiffness, reverse: bool, slave: int) -> float:
    """Return a slave node's cached damping time constant [s]."""
    times = layer.plate_tau if reverse else layer.bullet_tau
    if times is None:
        raise ValueError("nodal damping requires the surface layer time constants")
    return float(times[slave])


def contact_layer_stiffness(
    cfg: Config,
    plate_loops: list[list[int]],
    plate_owner: tuple[npt.NDArray[np.int64], ...],
    bullet_loops: list[list[int]],
    bullet_owner: tuple[npt.NDArray[np.int64], ...],
    ref_coords: npt.NDArray[np.float64],
    elements: ElementBlocks | None = None,
    active: npt.NDArray[np.float64] | None = None,
) -> LayerStiffness:
    """Return volume blocks, nodal support and all-face layer stiffness."""
    plate, bullet = cfg.properties.plate, cfg.properties.bullet
    layer = layer_stiffness(
        plate_loops,
        plate_owner,
        bullet_loops,
        bullet_owner,
        plate.lam + 2.0 * plate.mu,
        bullet.lam + 2.0 * bullet.mu,
        ref_coords,
        np.asarray(ref_coords).shape[0],
    )
    plate_tau, bullet_tau = nodal_damping_times(cfg, layer.plate_node, layer.bullet_node)
    layer = replace(layer, plate_tau=plate_tau, bullet_tau=bullet_tau)
    if elements is None:
        raise ValueError("nodal contact needs the mesh's volume elements (surface.ElementBlocks)")
    # (nodal contact scale) per node the elastic nodal diagonal block over
    # its unique ACTIVE incident elements
    node_D, node_Dmax = assemble_node_blocks(elements, active, np.asarray(ref_coords).shape[0])
    layer = replace(layer, elements=elements, node_D=node_D, node_Dmax=node_Dmax)
    return layer


def contact_topology_digest(setup: ContactSetup, topo: ContactTopology) -> str:
    """Return the sha256 of what defines the contact channel.

    The partition builder keeps this digest as diagnostic metadata; it does
    not compare serial and MPI digests or publish a contact_topology
    manifest field. The eroding surface's records (adjacency, the initial
    master keys) enter when present; its event counters (surface_events) do
    not: they are the run's history, not the object.
    """
    import hashlib

    h = hashlib.sha256()

    def _arr(a: list[float] | npt.NDArray[Any], dtype: npt.DTypeLike) -> None:
        a = np.ascontiguousarray(np.asarray(a, dtype=dtype))
        h.update(np.asarray(a.shape, dtype=np.int64).tobytes())
        h.update(a.tobytes())

    def _faces(face_lists: Sequence[Sequence[int]]) -> None:
        lens = np.asarray([len(f) for f in face_lists], dtype=np.int64)
        flat = np.asarray([int(v) for f in face_lists for v in f], dtype=np.int64)
        _arr(lens, np.int64)
        _arr(flat, np.int64)

    def _owner(cell: list[tuple[npt.NDArray[np.int64], ...]]) -> None:
        idx, ptr, cnt = cell[0]
        _arr(idx, np.int64)
        _arr(ptr, np.int64)
        _arr(cnt, np.int64)

    def _shares(cell: list[ShareTable]) -> None:
        verts, faces, shares = cell[0][0], cell[0][1], cell[0][2]
        _arr(verts, np.int64)
        _arr(faces, np.int64)
        _arr(shares, np.float64)
        # the entries' normals and kinds: the only new columns of the
        # digest
        normals = getattr(cell[0], "normals", None)
        if normals is not None:
            _arr(normals, np.float64)
            _arr(np.asarray(cell[0].oriented, dtype=np.int64), np.int64)

    _arr(setup.ref_coords, np.float64)
    _faces(topo.master_el_verts)
    _faces(topo.bullet_master_el_verts)
    _faces(topo.bullet_surf_faces)
    _arr(list(topo.slave_nodes), np.int64)
    _arr(list(topo.plate_slave_nodes), np.int64)
    _arr(topo.bullet_verts_sorted, np.int64)
    _arr(np.sort(np.asarray(topo.plate_verts_arr, dtype=np.int64)), np.int64)
    _arr(topo.A_ref_bullet, np.float64)
    _arr(topo.A_ref_plate, np.float64)
    _owner(topo.owner_plate)
    _owner(topo.owner_bullet)
    _arr(topo.owner_el_plate[0], np.int64)
    _arr(topo.owner_el_bullet[0], np.int64)
    _arr(topo.owner_el_bsurf[0], np.int64)
    _shares(topo.face_shares_plate)
    _shares(topo.face_shares_bullet)
    if topo.adjacency is not None:
        _arr(topo.adjacency.owners, np.int64)
        _arr(topo.adjacency.body, np.int64)
        _arr(topo.adjacency.el_body, np.int64)
        _faces(topo.adjacency.keys)
    if topo.master_keys_initial is not None:
        _faces(sorted(topo.master_keys_initial))
    for surface in topo.feature_surfaces:
        h.update(b"physical-feature-boundary" if surface is not None else b"local-feature-patch")
        if surface is not None:
            _faces(surface)
    h.update(b"adjacency" if topo.adjacency is not None else b"no-adjacency")
    _arr([setup.n_verts], np.int64)
    _arr(
        [
            setup.h_min,
            setup.h_contact,
            setup.d_kin,
            setup.sigma_cap,
            setup.tau_max,
            setup.kn,
            setup.cn,
            setup.kt,
        ],
        np.float64,
    )
    h.update(
        (
            f"{setup.role}|{int(setup.forward_pass)}|{int(setup.reverse_pass)}|"
            f"{int(setup.forward_search)}|{int(setup.reverse_search)}"
        ).encode()
    )
    _layer = topo.layer_stiffness[0]
    if _layer is not None:
        h.update(b"layer-stiffness")
        for _a in (_layer.plate_face, _layer.plate_node, _layer.bullet_face, _layer.bullet_node):
            _arr(_a, np.float64)
    return h.hexdigest()


def contact_entry_kinds(topo: ContactTopology) -> EntryKinds:
    """Return the topology's diagnostic slave-entry counts per table.

    The serial production topology carries oriented entries only (its
    retained orphans are scalars, not entries); under MPI the refreshed
    custodian tables carry each retained orphan as one unoriented entry
    (distributed/surface.py refresh); otherwise an unoriented entry is an
    explicit table declaration. The partition retains these counts beside
    its diagnostic digest; no manifest publication is implied.
    """
    out: EntryKinds = {}
    for name in ("plate", "bullet"):
        table = getattr(topo, "face_shares_" + name)[0]
        if getattr(table, "normals", None) is None:
            out[name] = "absent"
        else:
            n_or = int(np.count_nonzero(table.oriented))
            out[name] = {"oriented": n_or, "unoriented": len(table.oriented) - n_or}
    return out


def compact_topology(
    node_ids: npt.NDArray[np.int64],
    faces: tuple[ContactFace, ...],
    slave_areas: dict[int, float],
    role: str = "bullet_slave",
    *,
    slave_entries: SlaveEntries | None,
    reference_checks: ReferenceGeometryChecks | None = None,
    node_lookup: dict[int, int] | None = None,
    face_lookup: dict[int, int] | None = None,
) -> ContactTopology:
    """Construct local topology, optionally reusing inventory ID maps.

    Pass the entry table explicitly. Each global node maps to a list of
    shares and optional outward normals. An entry without a normal has
    factor one. Passing None denotes a missing table, which is rejected
    when a pair needs it.
    """
    lookup = {int(g): i for i, g in enumerate(node_ids)} if node_lookup is None else node_lookup
    face_lookup = {f.number: i for i, f in enumerate(faces)} if face_lookup is None else face_lookup
    connectivity = ContactFaceConnectivity.from_loops([f.vertices for f in faces], lookup)
    loops = connectivity.loops()
    counts = np.fromiter((len(f.owner_vertices) for f in faces), dtype=np.int64, count=len(faces))
    owner_vertices = np.fromiter(
        map(lookup.__getitem__, chain.from_iterable(f.owner_vertices for f in faces)),
        dtype=np.int64,
        count=int(counts.sum()),
    )
    triple = (owner_vertices, np.repeat(np.arange(len(faces), dtype=np.int64), counts), counts)
    neighbors = [{face_lookup[g] for g in f.neighbors if g in face_lookup} for f in faces]
    slaves = sorted(lookup[g] for g in slave_areas)
    areas = {lookup[g]: a for g, a in slave_areas.items()}
    area_array = np.zeros(len(node_ids))
    for n, a in areas.items():
        area_array[n] = a
    empty = np.zeros(0, dtype=np.int64)
    empty_triple = (empty.copy(), empty.copy(), empty.copy())
    shares = entry_table(slave_entries, lookup, len(node_ids))
    topo = ContactTopology(
        # the distributed lanes' evidence: the halo carries no lane status
        # and no lane builds a shadow (distributed/solver.py feature
        # evidence without lanes / masked) -- the no one-body lane evidence
        # is available in a compact view.
        one_body=False,
        master_el_verts=loops,
        master_el_verts_ord=[loops],
        master_neighbors=[neighbors],
        master_ring_ordered=[[[i, *sorted(nb)] for i, nb in enumerate(neighbors)]],
        fast_static=[None],
        reference_checks=[reference_checks],
        face_connectivity=[connectivity, None],
        plate_verts_arr=empty.copy(),
        plate_slave_nodes=[],
        plate_slave_trib_area={},
        A_ref_plate=np.zeros(len(node_ids)),
        owner_plate=[triple],
        owner_el_plate=[np.arange(len(faces), dtype=np.int64)],
        bullet_master_el_verts=[],
        bullet_surf_faces=[],
        bullet_verts_all=set(slaves),
        bullet_verts_sorted=np.asarray(slaves, dtype=np.int64),
        slave_nodes=slaves,
        slave_trib_area=areas,
        A_ref_bullet=area_array,
        owner_bullet=[empty_triple],
        owner_el_bullet=[empty.copy()],
        owner_el_bsurf=[empty.copy()],
        adjacency=None,
        face_shares_plate=[shares],
        face_shares_bullet=[shares],
        master_keys_initial=frozenset(),
        surface_events={
            "rebuilds": 0,
            "faces_removed": 0,
            "faces_exposed": 0,
            "physical_changes": 0,
            "pairs_closed": 0,
            "keys_remapped": 0,
            "released_E": 0.0,
            "released_Et": 0.0,
            "orphan_nodes_in_contact": 0,
        },
    )  # the MPI engine copies this seed
    if role == "plate_slave":
        topo = replace(
            topo,
            master_el_verts=[],
            master_el_verts_ord=[[]],
            master_neighbors=[[]],
            face_connectivity=[None, connectivity],
            master_ring_ordered=[[]],
            owner_plate=[empty_triple],
            owner_el_plate=[empty.copy()],
            plate_verts_arr=np.asarray(slaves, dtype=np.int64),
            plate_slave_nodes=slaves,
            plate_slave_trib_area=areas,
            A_ref_plate=area_array,
            bullet_master_el_verts=loops,
            bullet_surf_faces=loops,
            bullet_verts_all={v for row in loops for v in row},
            bullet_verts_sorted=np.asarray(
                sorted({v for row in loops for v in row}), dtype=np.int64
            ),
            slave_nodes=[],
            slave_trib_area={},
            A_ref_bullet=np.zeros(len(node_ids)),
            owner_bullet=[triple],
            owner_el_bullet=[np.arange(len(faces), dtype=np.int64)],
        )
    return topo
