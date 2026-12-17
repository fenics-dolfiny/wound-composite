"""Mixed-mesh graph partitioning and physical ownership records.

Startup planning assigns each volume cell to a worker. Ownership records
carry the resulting local mesh identities and temporary root discovery
maps. Partition selection changes scheduling and leaves FE operators
unchanged.
"""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from imppy.config import Config
    from imppy.geometry.mesh import GlobalMeshData


@dataclass(frozen=True, slots=True)
class MeshReference:
    """Local reference coordinates [m] and plate-side geometric probes.

    plate_nodes selects z >= -1e-12 m for geometric probes. This coordinate
    test does not classify material bodies or select contact surfaces.
    """

    coordinates: np.ndarray
    plate_nodes: npt.NDArray[np.intp]

    @property
    def plate_coordinates(self) -> np.ndarray:
        """Materialize probe coordinates on demand."""
        return self.coordinates[self.plate_nodes, :]

    @classmethod
    def from_coordinates(cls, coordinates: np.ndarray) -> MeshReference:
        nodes = np.flatnonzero(coordinates[:, 2] >= -1e-12)
        return cls(coordinates, nodes)


@dataclass(frozen=True, slots=True)
class MeshOwnership:
    """Temporary root-only maps in canonical whole-mesh numbering."""

    reference_coordinates: np.ndarray
    vertices: list
    elements: list
    vertex_owners: np.ndarray
    element_owners: np.ndarray


@dataclass(frozen=True, slots=True)
class MeshPartition:
    """Local mesh identities and canonical DC colours."""

    reference: MeshReference
    vertex_ids: np.ndarray
    vertex_owners: np.ndarray
    owned_vertices: np.ndarray
    element_ids: np.ndarray
    element_colours: np.ndarray
    global_vertices: int


@dataclass(frozen=True, slots=True)
class PartitionPlan:
    owners: np.ndarray  # zero-based worker numbers, by global cell ID
    loads: np.ndarray
    method: str
    edge_policy: str
    class_report: dict | None = None  # active-option startup metadata only


def _inventory(reference: GlobalMeshData) -> list[npt.NDArray[np.int64]]:
    ne, nv = reference.cell_count, len(reference.coordinates)
    missing = np.empty(0, dtype=np.int64)
    rows = [missing] * ne
    for block in reference.cell_blocks:
        cells, ids = np.asarray(block.cells), np.asarray(block.global_cell_ids)
        if (
            cells.dtype.kind not in "iu"
            or cells.ndim != 2
            or cells.shape[1] not in (4, 6, 8)
            or ids.dtype.kind not in "iu"
            or ids.shape != (len(cells),)
        ):
            raise ValueError("partition requires linear cells and integer global cell identities")
        for cell, number in zip(cells, ids):
            number = int(number)
            if not 0 <= number < ne or rows[number] is not missing:
                raise ValueError("partition cell identities must be unique and dense")
            if np.any(cell < 0) or np.any(cell >= nv) or len(np.unique(cell)) != len(cell):
                raise ValueError("partition connectivity has an invalid or repeated vertex")
            rows[number] = np.asarray(cell, dtype=np.int64)
    if any(row is missing for row in rows):
        raise ValueError("partition cell identities must be unique and dense")
    return rows


GP_TOLERANCE = 1.03


def focus_zone_distance(
    centroid: npt.NDArray[np.float64], centres: npt.NDArray[np.float64]
) -> float:
    """Return the minimum XY distance [m] to impact centres, or +inf."""
    return (
        float(np.hypot(centres[:, 0] - centroid[0], centres[:, 1] - centroid[1]).min())
        if len(centres)
        else np.inf
    )


def partition_class_tolerance(
    weights: list[float] | npt.NDArray[np.float64], workers: int
) -> float:
    """Return the load-imbalance allowance for indivisible cell costs."""
    values = np.asarray(weights, dtype=float)
    if (
        values.ndim != 1
        or not len(values)
        or not np.all(np.isfinite(values))
        or np.any(values < 0.0)
        or isinstance(workers, bool)
        or not isinstance(workers, Integral)
        or workers < 1
    ):
        raise ValueError("partition class needs finite nonnegative weights and positive workers")
    with np.errstate(over="ignore", invalid="ignore"):
        total, largest = float(np.sum(values)), float(np.max(values))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("partition class needs a positive finite total")
    limit = max(GP_TOLERANCE, 1.0 + (largest / total) * int(workers))
    if not np.isfinite(limit):
        raise ValueError("partition class tolerance is unrepresentable")
    return limit


def _cell_bodies(reference: GlobalMeshData, cfg: Config) -> npt.NDArray[np.int8]:
    """Resolve one body per cell in global order for scheduling."""
    by_material = cfg.body_by_material
    by_tag = {
        int(tag): by_material.get(name)
        for name, (dimension, tag) in reference.physical_groups.items()
        if dimension == 3
    }
    bodies = np.full(reference.cell_count, -1, dtype=np.int8)
    for block in reference.cell_blocks:
        ids, tags = block.global_cell_ids, block.material_tags
        if (
            ids.shape != (len(block.cells),)
            or tags.shape != ids.shape
            or ids.dtype.kind not in "iu"
            or tags.dtype.kind not in "iu"
        ):
            raise ValueError("partition requires one integer cell ID and material tag per cell")
        for raw, tag in zip(ids, tags):
            number = int(raw)
            if not 0 <= number < len(bodies) or bodies[number] != -1:
                raise ValueError("partition cell identities must be unique and dense")
            selected = by_tag.get(int(tag))
            if selected not in (0, 1):
                raise ValueError("partition material is not mapped to a configured body")
            bodies[number] = selected
    return bodies


def partition_class_weights(
    reference: GlobalMeshData,
    cfg: Config,
    names: tuple[str, ...],
    workers: int,
    points: npt.ArrayLike,
) -> tuple[tuple[str, ...], npt.NDArray[np.float64], list[tuple[Any, ...]]]:
    """Balance-class weights in dense global cell order; scheduling only.

    points supplies positive work costs. The driver uses material-rule
    counts at max(irs_order,1), so IRS0 keeps the standard-rule cost
    estimate without changing its mechanical point layout. No class
    array/topology is constructed when the option is empty.
    """
    from imppy.config import PARTITION_CLASSES

    if any(name not in PARTITION_CLASSES for name in names) or len(set(names)) != len(names):
        raise ValueError("partition class names must be distinct supported classes")
    points = np.asarray(points, dtype=float)
    if (
        points.shape != (reference.cell_count,)
        or not np.all(np.isfinite(points))
        or np.any(points <= 0.0)
    ):
        raise ValueError("partition classes require one positive finite GP count per global cell")
    body = None
    kept, columns, dropped = [], [], []
    for name in names:
        if name == "projectile":
            if body is None:
                body = _cell_bodies(reference, cfg)
            weights = np.where(body == 1, points, 0.0)
        elif name == "contact_faces":
            if not cfg.contact.surf_all:
                dropped.append(
                    (
                        name,
                        "the master faces are selected with a length scale of the contact setup "
                        "(contact.surf_all is off)",
                    )
                )
                continue
            from imppy.contact.setup import target_boundary_faces
            from imppy.fem.topology import BOUNDARY, VOLUME, TopologyView

            topology = TopologyView(reference, cfg.body_by_material)
            _, master, _ = target_boundary_faces(
                topology, BOUNDARY, VOLUME, cfg.target_materials, surf_all=True
            )
            incident: dict[int, list[int]] = {}
            for cell in topology.Elements(VOLUME):
                if cell.mat in cfg.target_materials:
                    for vertex in cell.vertices:
                        incident.setdefault(vertex.nr, []).append(cell.nr)
            weights = np.zeros(reference.cell_count)
            for face in master:
                owners = set(incident.get(face[0], ()))
                for vertex in face[1:]:
                    owners &= set(incident.get(vertex, ()))
                if not owners:
                    raise ValueError("partition classes: a contact master face has no target cell")
                # Attribution is to canonical global ID, never block
                # enumeration. This does not change the physical cell/node
                # owner convention.
                weights[min(owners)] += 1.0
        elif name == "impact_zone":
            if body is None:
                body = _cell_bodies(reference, cfg)
            radius = float(cfg.parallel.partition_focus_radius)
            centres = np.asarray(
                [(float(zone.x), float(zone.y)) for zone in cfg.geometry.bullets_zones], dtype=float
            ).reshape(-1, 2)
            if not np.isfinite(radius) or radius < 0.0 or not np.all(np.isfinite(centres)):
                raise ValueError(
                    "partition impact zone needs finite centres and nonnegative radius"
                )
            if not radius > 0.0:
                dropped.append((name, "parallel.partition.gp.focus_radius is zero"))
                continue
            if not len(centres):
                dropped.append((name, "the input has no impact zone"))
                continue
            weights = np.zeros(reference.cell_count)
            for block in reference.cell_blocks:
                for cell, number in zip(block.cells, block.global_cell_ids):
                    number = int(number)
                    if body[number] == 1:
                        continue
                    centroid = reference.coordinates[cell].mean(axis=0)
                    if focus_zone_distance(centroid, centres) <= radius:
                        weights[number] = points[number]
        else:
            raise ValueError("unknown partition class " + repr(name))
        members = int(np.count_nonzero(weights))
        if not members:
            dropped.append((name, "no cell of this class"))
        elif members < workers:
            dropped.append(
                (name, str(members) + " cells of this class for " + str(workers) + " workers")
            )
        else:
            kept.append(name)
            columns.append(weights)
    array = np.column_stack(columns) if columns else np.zeros((reference.cell_count, 0))
    return tuple(kept), array, dropped


def gp_costs(reference: GlobalMeshData, cfg: Config) -> npt.NDArray[np.float64]:
    """GP/focus/front scheduling costs; unit factors need no cell geometry.

    IRS0 uses IRS1 point counts; higher orders use their selected rule.
    These are relative work estimates, not measured runtimes or integration
    weights. Keep the ordinary path for malformed geometry and explicit
    floating-point exception handlers. Material mapping is checked even
    with unit factors.
    """
    from imppy.fem.quadrature import integration_rule

    costs = np.empty(reference.cell_count)
    p = cfg.parallel
    radius, focus, bullet, front = (
        float(p.partition_focus_radius),
        float(p.partition_focus_weight),
        float(p.partition_bullet_weight),
        float(p.partition_bullet_front),
    )
    if (
        not all(np.isfinite(x) for x in (radius, focus, bullet, front))
        or radius < 0.0
        or focus < 1.0
        or bullet < 1.0
        or front < 0.0
        or (focus > 1.0 and radius <= 0.0)
    ):
        raise ValueError("partition focus/front costs are invalid")
    if front > 0.0 and bullet <= 1.0:
        raise ValueError("partition bullet front requires a bullet cost above one")
    body = _cell_bodies(reference, cfg)
    axis = np.asarray(cfg.mesh.bullet_axis_dir, dtype=float)
    norm = float(np.linalg.norm(axis))
    if axis.shape != (3,) or not np.all(np.isfinite(axis)) or norm <= 0.0:
        raise ValueError("partition bullet axis must be a finite nonzero vector")
    axis = axis / norm
    centres = np.asarray(
        [(zone.x, zone.y) for zone in cfg.geometry.bullets_zones], dtype=float
    ).reshape(-1, 2)
    coordinates = reference.coordinates
    unit_geometry = (
        focus == 1.0
        and bullet == 1.0
        and all(mode in ("ignore", "warn") for mode in np.geterr().values())
        and type(coordinates) is np.ndarray
        and coordinates.dtype == np.float64
        and coordinates.ndim == 2
        and coordinates.shape[1] == 3
        and np.all(np.isfinite(coordinates))
    )
    point_limit = -np.inf
    if front > 0.0 and bullet > 1.0:
        for block in reference.cell_blocks:
            for cell, number in zip(block.cells, block.global_cell_ids):
                if body[number] == 1:
                    point_limit = max(
                        point_limit, float((reference.coordinates[cell] @ axis).max())
                    )
        point_limit -= front
    # One-point integration uses the standard-rule cost estimate for
    # partition weights.
    order = max(int(cfg.model.irs_order), 1)
    for block in reference.cell_blocks:
        count = len(integration_rule(block.cell_type, order).weights)
        cells = block.cells
        unit_block = (
            unit_geometry
            and type(cells) is np.ndarray
            and cells.dtype.kind in "iu"
            and cells.ndim == 2
            and cells.shape[1] in (4, 6, 8)
            and (not cells.size or (cells.min() >= 0 and cells.max() < len(coordinates)))
        )
        if unit_block:
            costs[block.global_cell_ids] = count
            continue
        for cell, number in zip(block.cells, block.global_cell_ids):
            centroid = reference.coordinates[cell].mean(axis=0)
            if body[number] == 1:
                factor = bullet if centroid @ axis >= point_limit else 1.0
            else:
                distance = focus_zone_distance(centroid, centres)
                factor = focus if distance <= radius else 1.0
            costs[int(number)] = count * factor
    if not np.all(np.isfinite(costs)) or np.any(costs <= 0.0):
        raise ValueError("partition costs must be finite and positive")
    return costs


def _preprocessed_macros(header: Path) -> dict[str, str] | None:
    """Object-like macros of a C header after preprocessing, or None.

    Runs the C preprocessor named by CC, else cc, gcc or clang. Returns
    None when none is available or it fails, so the caller can fall back to
    text.
    """
    candidates = [os.environ.get("CC", "").strip(), "cc", "gcc", "clang"]
    for candidate in filter(None, candidates):
        compiler = shutil.which(candidate.split()[0])
        if compiler is None:
            continue
        try:
            result = subprocess.run(
                [compiler, "-E", "-dM", "-x", "c", str(header)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if result.returncode == 0:
            return dict(re.findall(r"^#define\s+([A-Za-z_]\w*)\s+(.*?)\s*$", result.stdout, re.M))
    return None


class _Metis:
    """Typed binding to one paired environment header and library."""

    def __init__(self, prefix: Path) -> None:
        prefix = Path(prefix).resolve()
        header = prefix / "include/metis.h"
        library = prefix / "lib/libmetis.so"
        if not header.is_file() or not library.is_file():
            raise RuntimeError(
                "GP partition needs METIS headers and library in the active FEM environment"
            )
        if not library.resolve().is_relative_to(prefix):
            raise RuntimeError("METIS library must belong to the active FEM environment")
        # Commented macros and options have no effect on the C layout.
        source = re.sub(r"/\*.*?\*/|//[^\n]*", " ", header.read_text(), flags=re.S)
        resolved = _preprocessed_macros(header)

        def macro(name: str) -> int:
            # Configured headers (CMake's, as in PETSc's METIS) define the
            # ABI widths in both branches of an #ifdef. Use the values a C
            # compiler sees; without a preprocessor, refuse ambiguous text.
            if resolved is not None:
                value = resolved.get(name)
                if value is None or not value.isdigit():
                    raise RuntimeError("METIS header does not declare " + name)
                return int(value)
            matches = re.findall(r"^\s*#define\s+" + name + r"\s+(\d+)\s*$", source, re.M)
            if not matches:
                raise RuntimeError("METIS header does not declare " + name)
            if len(set(matches)) != 1:
                raise RuntimeError(
                    "METIS header defines " + name + " conditionally; "
                    "a C preprocessor (CC or cc) is required to resolve it"
                )
            return int(matches[0])

        if (macro("METIS_VER_MAJOR"), macro("METIS_VER_MINOR")) != (5, 1):
            raise RuntimeError("GP partition requires the qualified METIS 5.1 C API")
        idx_width, real_width = macro("IDXTYPEWIDTH"), macro("REALTYPEWIDTH")
        if idx_width not in (32, 64) or real_width not in (32, 64):
            raise RuntimeError("unsupported METIS index or real ABI")
        self.index = ctypes.c_int32 if idx_width == 32 else ctypes.c_int64
        self.real = ctypes.c_float if real_width == 32 else ctypes.c_double
        self.dtype = np.dtype("int32" if idx_width == 32 else "int64")
        self.real_dtype = np.dtype("float32" if real_width == 32 else "float64")
        if ctypes.sizeof(self.index) * 8 != idx_width or ctypes.sizeof(self.real) * 8 != real_width:
            raise RuntimeError("METIS header and ctypes scalar sizes disagree")
        self.noptions = macro("METIS_NOPTIONS")
        options = re.search(r"typedef\s+enum\s*\{([^{}]*)\}\s*moptions_et\s*;", source, re.S)
        if options is None:
            raise RuntimeError("METIS header does not declare its option enumeration")
        names = re.findall(r"\bMETIS_OPTION_[A-Z0-9_]+\b", options.group(1))
        if "=" in options.group(1):
            raise RuntimeError("unsupported explicitly valued METIS option enumeration")
        self.options = {name: index for index, name in enumerate(names)}
        for name in (
            "METIS_OPTION_SEED",
            "METIS_OPTION_NUMBERING",
            "METIS_OPTION_CONTIG",
            "METIS_OPTION_NCUTS",
        ):
            if name not in self.options or self.options[name] >= self.noptions:
                raise RuntimeError("METIS header does not provide the required option " + name)
        self.library = ctypes.CDLL(str(library.resolve()))
        ip, rp = ctypes.POINTER(self.index), ctypes.POINTER(self.real)
        self.library.METIS_SetDefaultOptions.argtypes = [ip]
        self.library.METIS_SetDefaultOptions.restype = ctypes.c_int
        self.library.METIS_MeshToDual.argtypes = [
            ip,
            ip,
            ip,
            ip,
            ip,
            ip,
            ctypes.POINTER(ip),
            ctypes.POINTER(ip),
        ]
        self.library.METIS_MeshToDual.restype = ctypes.c_int
        self.library.METIS_PartGraphKway.argtypes = [
            ip,
            ip,
            ip,
            ip,
            ip,
            ip,
            ip,
            ip,
            rp,
            rp,
            ip,
            ip,
            ip,
        ]
        self.library.METIS_PartGraphKway.restype = ctypes.c_int
        self.library.METIS_Free.argtypes = [ctypes.c_void_p]
        self.library.METIS_Free.restype = ctypes.c_int
        self.lock = threading.Lock()

    def pointer(
        self, values: npt.NDArray[np.int32] | npt.NDArray[np.int64]
    ) -> ctypes._Pointer[ctypes.c_int32] | ctypes._Pointer[ctypes.c_int64]:
        if values.dtype != self.dtype or not values.flags.c_contiguous or not values.flags.aligned:
            raise ValueError("METIS requires aligned contiguous indices of the configured width")
        if self.index is ctypes.c_int32:
            return values.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        return values.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))

    def partition(
        self,
        rows: list[npt.NDArray[np.int64]],
        nv: int,
        costs: npt.NDArray[np.float64],
        workers: int,
        shared_vertices: bool,
        *,
        classes: npt.ArrayLike | None = None,
        tolerances: list[float] | None = None,
    ) -> npt.NDArray[np.int32] | tuple[npt.NDArray[np.int32], int]:
        """Partition the cell dual graph with integer-scaled work weights.

        rows contains global vertex indices per cell; nv is the vertex
        count. costs supplies the primary cell-work weights. Optional
        classes adds one to three nonnegative per-cell weight columns, with
        one imbalance factor above one per column in tolerances. Return
        owners in input cell order, or (owners, edge_cut) when classes is
        supplied.
        """
        ne = len(rows)
        if not 2 <= workers <= min(ne, int(np.iinfo(np.int32).max)):
            raise ValueError("METIS requires at least two workers and one cell per worker")
        if costs.shape != (ne,) or not np.all(np.isfinite(costs)) or np.any(costs <= 0.0):
            raise ValueError("METIS requires one positive finite cost per cell")
        limit = np.iinfo(self.dtype).max
        budget = float(limit) / 16.0
        total = sum(float(value) for value in costs)
        if ne > budget / 2.0 or nv > limit or sum(len(row) for row in rows) > limit:
            raise ValueError("partition exceeds the safe METIS index/weight range")
        if not np.isfinite(total) or total <= 0.0:
            raise ValueError("partition total cost must be finite and positive")
        offsets = np.asarray(np.r_[0, np.cumsum([len(row) for row in rows])], dtype=self.dtype)
        vertices = np.asarray(np.concatenate(rows), dtype=self.dtype)
        weights = np.maximum(1, np.floor(costs / total * budget)).astype(self.dtype)
        constraints = 1
        if classes is not None:
            extra = np.asarray(classes, dtype=float)
            bounds = np.asarray(tolerances, dtype=float)
            if (
                extra.ndim != 2
                or extra.shape[0] != ne
                or not 1 <= extra.shape[1] <= 3
                or bounds.shape != (extra.shape[1],)
                or not np.all(np.isfinite(extra))
                or np.any(extra < 0.0)
                or not np.all(np.isfinite(bounds))
                or np.any(bounds <= 1.0)
            ):
                raise ValueError(
                    "partition classes need bounded nonnegative cell weights and limits above one"
                )
            constraints += extra.shape[1]
            if ne > limit // constraints:
                raise ValueError("partition class matrix exceeds METIS index range")
            with np.errstate(over="ignore", invalid="ignore"):
                totals = np.sum(extra, axis=0)
            if not np.all(np.isfinite(totals)) or np.any(totals <= 0.0):
                raise ValueError("partition class totals must be finite and positive")
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                scaled = np.floor(extra / totals[None, :] * budget)
            if (
                not np.all(np.isfinite(scaled))
                or np.any(scaled < 0.0)
                or np.any(scaled > budget)
                or np.any(np.max(scaled, axis=0) < 1.0)
            ):
                raise ValueError("partition class integer weights are unrepresentable")
            combined = np.empty((ne, constraints), dtype=self.dtype)
            combined[:, 0] = weights
            combined[:, 1:] = scaled.astype(self.dtype)
            weights = combined
            with np.errstate(over="ignore", invalid="ignore"):
                imbalance = np.asarray([1.03, *bounds], dtype=self.real_dtype)
            if not np.all(np.isfinite(imbalance)) or np.any(imbalance <= 1.0):
                raise ValueError("partition class limits are outside the METIS real ABI")
        else:
            if tolerances is not None:
                raise ValueError("partition tolerances require classes")
            imbalance = np.array([1.03], dtype=self.real_dtype)
        options = np.empty(self.noptions, dtype=self.dtype)
        if self.library.METIS_SetDefaultOptions(self.pointer(options)) != 1:
            raise RuntimeError("METIS default-option initialization failed")
        for name, value in (("SEED", 0), ("NUMBERING", 0), ("CONTIG", 0), ("NCUTS", 4)):
            options[self.options["METIS_OPTION_" + name]] = value
        assignment = np.empty(ne, dtype=self.dtype)
        ncell, nnode, ncommon, numbering = (self.index(value) for value in (ne, nv, 3, 0))
        ncon, parts, cut = (self.index(value) for value in (constraints, workers, 0))
        ip = ctypes.POINTER(self.index)
        raw_offsets, raw_edges = ip(), ip()
        # METIS owns its temporary adjacency arrays. Inputs and outputs
        # here are private NumPy buffers, alive throughout the
        # GIL-releasing call.
        with self.lock:
            try:
                status = self.library.METIS_MeshToDual(
                    ctypes.byref(ncell),
                    ctypes.byref(nnode),
                    self.pointer(offsets),
                    self.pointer(vertices),
                    ctypes.byref(ncommon),
                    ctypes.byref(numbering),
                    ctypes.byref(raw_offsets),
                    ctypes.byref(raw_edges),
                )
                if status != 1:
                    raise RuntimeError("METIS mesh graph construction failed")
                xadj = np.ctypeslib.as_array(raw_offsets, shape=(ne + 1,))
                nedges = int(xadj[-1])
                if nedges < 0 or nedges > limit // 8:
                    raise RuntimeError("METIS produced an invalid or oversized graph")
                edge_weights = None
                if shared_vertices:
                    edges = (
                        np.ctypeslib.as_array(raw_edges, shape=(nedges,))
                        if nedges
                        else np.empty(0, dtype=self.dtype)
                    )
                    vertex_sets = [set(map(int, row)) for row in rows]
                    edge_weights = np.asarray(
                        [
                            len(vertex_sets[e].intersection(vertex_sets[int(edges[j])]))
                            for e in range(ne)
                            for j in range(int(xadj[e]), int(xadj[e + 1]))
                        ],
                        dtype=self.dtype,
                    )
                status = self.library.METIS_PartGraphKway(
                    ctypes.byref(ncell),
                    ctypes.byref(ncon),
                    raw_offsets,
                    raw_edges,
                    self.pointer(weights),
                    None,
                    None if edge_weights is None else self.pointer(edge_weights),
                    ctypes.byref(parts),
                    None,
                    imbalance.ctypes.data_as(ctypes.POINTER(self.real)),
                    self.pointer(options),
                    ctypes.byref(cut),
                    self.pointer(assignment),
                )
                if status != 1:
                    raise RuntimeError("METIS weighted work partition failed")
            finally:
                if raw_offsets:
                    self.library.METIS_Free(raw_offsets)
                if raw_edges:
                    self.library.METIS_Free(raw_edges)
        result = assignment.astype(np.int32)
        if classes is not None:
            if int(cut.value) < 0:
                raise RuntimeError("METIS returned a negative class edge cut")
            return result, int(cut.value)
        return result


def _metis_prefixes() -> tuple[Path, ...]:
    """Candidate METIS installation prefixes, most specific first.

    IMPY_METIS_PREFIX selects one prefix explicitly. Otherwise the active
    Python environment is tried first, then PETSc's own installation
    (PETSC_DIR/PETSC_ARCH), whose METIS is already loaded by DOLFINx.
    """
    explicit = os.environ.get("IMPY_METIS_PREFIX")
    if explicit:
        return (Path(explicit),)
    prefixes = [Path(sys.prefix)]
    petsc_dir, petsc_arch = os.environ.get("PETSC_DIR"), os.environ.get("PETSC_ARCH")
    if petsc_dir and petsc_arch and ":" not in petsc_arch:
        prefixes.append(Path(petsc_dir) / petsc_arch)
    return tuple(prefixes)


@lru_cache(maxsize=1)
def _metis() -> _Metis:
    prefixes = _metis_prefixes()
    for prefix in prefixes:
        if (prefix / "include/metis.h").is_file() and (prefix / "lib/libmetis.so").is_file():
            return _Metis(prefix)
    # Report the refusal for the most specific candidate.
    return _Metis(prefixes[0])


def partition_reference(
    reference: GlobalMeshData, workers: int, cfg: Config | None = None
) -> PartitionPlan:
    """Root-only plan; physical MPI rank is worker number plus one."""
    if (
        isinstance(workers, bool)
        or not isinstance(workers, Integral)
        or not 1 <= workers <= reference.cell_count
    ):
        raise ValueError("partition requires at least one cell per worker")
    workers = int(workers)
    rows = _inventory(reference)
    policy = "dolfinx" if cfg is None else cfg.parallel.partition
    if policy not in ("dolfinx", "gp"):
        raise ValueError("unknown configured mesh partition policy")
    edges = "unit" if cfg is None else cfg.parallel.partition_edges
    if edges not in ("unit", "shared_vertices") or (policy == "dolfinx" and edges != "unit"):
        raise ValueError("shared-vertex interface costs require the GP partition")
    requested = ()
    if cfg is not None and getattr(cfg.parallel, "partition_classes", ""):
        from imppy.config import partition_class_names

        requested = partition_class_names(cfg.parallel.partition_classes)
    if requested and (
        policy != "gp"
        or cfg.parallel.partition_focus_weight != 1.0
        or cfg.parallel.partition_bullet_weight != 1.0
    ):
        raise ValueError("partition classes require GP partition and both cost factors equal one")
    costs = gp_costs(reference, cfg) if policy == "gp" else np.ones(reference.cell_count)
    kept, weights, limits, dropped, edge_cut = (), None, None, None, None
    if requested:
        if workers > np.iinfo(np.int32).max:
            raise ValueError("partition class owners exceed physical rank range")
        kept, weights, dropped = partition_class_weights(reference, cfg, requested, workers, costs)
        limits = [partition_class_tolerance(weights[:, j], workers) for j in range(len(kept))]
        for name, reason in dropped:
            print("[partition gp] class " + name + " is not balanced: " + reason)
    method = "metis-gp" if policy == "gp" else "dolfinx-scotch"
    if workers == 1:
        owners = np.zeros(reference.cell_count, dtype=np.int32)
        if requested:
            edge_cut = 0
    elif policy == "gp":
        if kept:
            owners, edge_cut = _metis().partition(
                rows,
                len(reference.coordinates),
                costs,
                workers,
                edges == "shared_vertices",
                classes=weights,
                tolerances=limits,
            )
        else:
            # Keep the original one-constraint call, weights and options
            # when inactive or when every requested class was explicitly
            # dropped.
            owners = _metis().partition(
                rows, len(reference.coordinates), costs, workers, edges == "shared_vertices"
            )
    else:
        from dolfinx import graph, mesh
        from mpi4py import MPI

        cell_types = [getattr(mesh.CellType, block.cell_type) for block in reference.cell_blocks]
        connectivity = [
            np.asarray(block.cells, dtype=np.int64).ravel() for block in reference.cell_blocks
        ]
        dual = mesh.build_dual_graph(MPI.COMM_SELF, cell_types, connectivity)
        # Select SCOTCH explicitly: ParMETIS rejects a valid disconnected
        # graph with no edges. Every worker must still receive a cell.
        destinations = graph.partitioner_scotch()(MPI.COMM_SELF, workers, dual, ghosting=False)
        if np.any(np.diff(destinations.offsets) != 1):
            raise RuntimeError("backend graph partition must assign exactly one owner per cell")
        ids = np.concatenate([block.global_cell_ids for block in reference.cell_blocks])
        owners = np.empty(reference.cell_count, dtype=np.int32)
        owners[ids] = np.asarray(destinations.array, dtype=np.int32)
    if (
        owners.shape != (reference.cell_count,)
        or np.any(owners < 0)
        or np.any(owners >= workers)
        or np.any(np.bincount(owners, minlength=workers) == 0)
    ):
        raise RuntimeError("graph partition produced an invalid or empty worker")
    loads = np.bincount(owners, weights=costs, minlength=workers)
    if not np.all(np.isfinite(loads)):
        raise ValueError("partition worker cost is unrepresentable")
    owners.flags.writeable = loads.flags.writeable = False
    if requested:
        class_loads = {
            name: np.bincount(owners, weights=weights[:, j], minlength=workers)
            for j, name in enumerate(kept)
        }
        if any(not np.all(np.isfinite(value)) for value in class_loads.values()):
            raise ValueError("partition class worker load is unrepresentable")
        report = dict(
            requested=list(requested),
            classes=list(kept),
            limits=limits,
            edge_cut=edge_cut,
            dropped=[dict(name=name, reason=reason) for name, reason in dropped],
            gauss_point_limit=GP_TOLERANCE,
            gauss_point_loads=loads.tolist(),
            class_loads={name: value.tolist() for name, value in class_loads.items()},
            reached={
                name: float(value.max() / value.mean()) for name, value in class_loads.items()
            },
            scope="Requested METIS balance limits and actual raw startup loads; not a "
            "guaranteed balance or performance result",
        )
        if kept:
            print(
                "[partition gp] classes "
                + repr(list(kept))
                + "; requested limits "
                + repr(limits)
                + "; reached max/mean "
                + repr(report["reached"])
                + "; edge cut "
                + repr(edge_cut)
            )
        return PartitionPlan(owners, loads, method, edges, report)
    return PartitionPlan(owners, loads, method, edges)
