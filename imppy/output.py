"""VTKHDF 2.0 temporal output from canonical arrays, without a FEM binding.

Reference points/topology are fixed. Displacement is an ordinary point
field. Only complete frames advance NSteps in the temporal VTKHDF schema.
The array writer has no MPI calls. Its collective adapter gathers
physical-owner rows supplied by the caller and may hand detached frames to
one I/O thread.
"""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO, overload

import numpy as np
import numpy.typing as npt

from imppy.reporting import HistoryRow

if TYPE_CHECKING:
    from concurrent.futures import Future
    from typing import Literal, TypeVar

    import h5py
    from mpi4py.MPI import Intracomm

    _T = TypeVar("_T")
    _FieldSchema = tuple[tuple[str, str, tuple[int, ...]], ...]
    _Fields = dict[str, npt.NDArray[np.float64]]
    _OwnerRows = tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], dict[str, _Fields]]

    from imppy.config import Config
    from imppy.constitutive.thermal import AdiabaticState
    from imppy.fem.operators import Geometry
    from imppy.geometry.mesh import GlobalMeshData, GmshMesh
    from imppy.regncontrol.hourglass import HourglassRuntime
    from imppy.reporting.event_timers import EventTimers
    from imppy.reporting.monitoring import SimulationMonitor
    from imppy.solver import ExplicitSolver

_VTK = {
    "tetrahedron": (10, (0, 1, 2, 3)),
    "prism": (13, (0, 1, 2, 3, 4, 5)),
    "hexahedron": (12, (0, 1, 3, 2, 4, 5, 7, 6)),
}


def _valid_frame_time(time: float, times: list[float], replace_last: bool) -> bool:
    if not math.isfinite(time):
        return False
    if replace_last:
        return bool(times) and time == times[-1]
    return not times or time > times[-1]


def _valid_field_name(name: str) -> bool:
    """Require one HDF5 link name that round-trips through UTF-8."""
    if not isinstance(name, str) or not name or name == "." or "/" in name or "\0" in name:
        return False
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _valid_field_shape(name: str, values: npt.NDArray[Any], count: int) -> bool:
    return (
        _valid_field_name(name)
        and values.dtype.kind in "fiu"
        and values.ndim in (1, 2)
        and values.shape[0] == count
        and (values.ndim == 1 or values.shape[1] >= 1)
    )


def _vtk_topology(
    reference: GlobalMeshData,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Pack validated cell connectivity in VTK order."""
    count = reference.cell_count
    types = np.zeros(count, dtype=np.uint8)
    offsets = np.zeros(count + 1, dtype=np.int64)
    for block in reference.cell_blocks:
        kind, permutation = _VTK[block.cell_type]
        ids, cells = block.global_cell_ids, block.cells
        if (
            ids.dtype.kind not in "iu"
            or ids.shape != (len(cells),)
            or np.any(ids < 0)
            or np.any(ids >= count)
        ):
            raise ValueError("output needs dense global cell identities")
        if (
            cells.dtype.kind not in "iu"
            or cells.shape != (len(ids), len(permutation))
            or np.any(cells < 0)
            or np.any(cells >= len(reference.coordinates))
        ):
            raise ValueError("invalid output cell connectivity")
        ordered = np.sort(cells, axis=1)
        if np.any(ordered[:, 1:] == ordered[:, :-1]):
            raise ValueError("repeated vertex in output cell")
        del ordered
        types[ids] = kind
        offsets[1:][ids] = len(permutation)
    # One ID per row means every duplicate also leaves a missing cell.
    if not count or np.any(types == 0):
        raise ValueError("output needs dense global cell identities")
    np.cumsum(offsets, out=offsets)
    connectivity = np.empty(offsets[-1], dtype=np.int64)
    for block in reference.cell_blocks:
        starts = offsets[block.global_cell_ids]
        for column, corner in enumerate(_VTK[block.cell_type][1]):
            connectivity[starts + column] = block.cells[:, corner]
    return types, offsets, connectivity


class VTKHDFOutput:
    """Write completed frames from canonical arrays through h5py."""

    def __init__(
        self,
        path: Path,
        reference: GlobalMeshData,
        *,
        gzip: int = 4,
        point_aliases: Mapping[str, bytes | str] | None = None,
    ) -> None:
        import h5py

        if type(gzip) is not int or not 0 <= gzip <= 9:
            raise ValueError("gzip level must be an integer in [0,9]")
        self.path, self.gzip = Path(path), gzip
        self.npoints, self.ncells = len(reference.coordinates), reference.cell_count
        self.times: list[float]
        self.schema: _FieldSchema | None
        self.closed, self.failed, self.times, self.schema = False, False, [], None
        self.point_aliases = dict(point_aliases or {})
        types, offsets, connectivity = _vtk_topology(reference)
        with h5py.File(self.path, "x") as handle:
            root = handle.create_group("VTKHDF")
            root.attrs["Version"] = np.asarray([2, 0], dtype=np.int64)
            root.attrs["Type"] = np.bytes_("UnstructuredGrid")
            for name, values in (
                ("NumberOfPoints", [self.npoints]),
                ("NumberOfCells", [self.ncells]),
                ("NumberOfConnectivityIds", [len(connectivity)]),
            ):
                root.create_dataset(name, data=np.asarray(values, dtype=np.int64))
            root.create_dataset("Points", data=reference.coordinates, dtype="<f8")
            root.create_dataset("Types", data=types)
            root.create_dataset("Offsets", data=offsets)
            root.create_dataset("Connectivity", data=connectivity)
            root.create_group("PointData")
            root.create_group("CellData")
            steps = root.create_group("Steps")
            steps.attrs["NSteps"] = np.int64(0)
            steps.create_group("PointDataOffsets")
            steps.create_group("CellDataOffsets")
            for name in ("Values", "PartOffsets", "NumberOfParts", "PointOffsets"):
                steps.create_dataset(
                    name,
                    shape=(0,),
                    maxshape=(None,),
                    chunks=(128,),
                    dtype="<f8" if name == "Values" else "<i8",
                )
            for name in ("CellOffsets", "ConnectivityIdOffsets"):
                steps.create_dataset(
                    name, shape=(0, 1), maxshape=(None, 1), chunks=(128, 1), dtype="<i8"
                )

    def append(
        self,
        time: float,
        *,
        point_fields: dict[str, npt.NDArray[np.float64]],
        cell_fields: dict[str, npt.NDArray[np.float64]],
        replace_last: bool = False,
    ) -> None:
        """Append one frame of finite binary64-representable values.

        Field dictionaries use canonical global point and cell row order.
        Each field has one scalar or a fixed component count per row. The
        first frame establishes the schema and times increase strictly. A
        terminal refresh may replace the last frame at exactly its existing
        time. Hide that frame through NSteps until its replacement is
        complete.
        """
        import h5py

        if self.closed or self.failed:
            raise RuntimeError("VTKHDF writer is closed or previously failed")
        time = float(time)
        if not _valid_frame_time(time, self.times, replace_last):
            raise ValueError(
                "output times must be finite; new frames must increase strictly and a "
                "last-frame refresh must match the existing last time"
            )
        prepared, schema = self._prepare_fields(point_fields, cell_fields)
        try:
            with h5py.File(self.path, "r+") as handle:
                root, k = handle["VTKHDF"], len(self.times) - (1 if replace_last else 0)
                if replace_last:
                    # A failed rewrite exposes only the complete earlier
                    # prefix.
                    root["Steps"].attrs.modify("NSteps", np.int64(k))
                    handle.flush()
                for (location, name), values in prepared.items():
                    self._write_field(root, location, name, values, k, replace_last)
                if self.schema is None:
                    for alias, source in self.point_aliases.items():
                        if isinstance(source, bytes):
                            try:
                                source = source.decode("utf-8")
                            except UnicodeDecodeError:
                                raise ValueError("invalid VTKHDF point-field alias") from None
                        if (
                            not _valid_field_name(alias)
                            or not _valid_field_name(source)
                            or alias in root["PointData"]
                            or source not in root["PointData"]
                        ):
                            raise ValueError("invalid VTKHDF point-field alias")
                        root["PointData"][alias] = root["PointData"][source]
                        root["Steps/PointDataOffsets"][alias] = root["Steps/PointDataOffsets"][
                            source
                        ]
                steps = root["Steps"]
                for name, value in (
                    ("Values", time),
                    ("PartOffsets", 0),
                    ("NumberOfParts", 1),
                    ("PointOffsets", 0),
                    ("CellOffsets", 0),
                    ("ConnectivityIdOffsets", 0),
                ):
                    dataset = steps[name]
                    dataset.resize((k + 1, *dataset.shape[1:]))
                    dataset[k] = value
                handle.flush()
                steps.attrs.modify("NSteps", np.int64(k + 1))
            if not replace_last:
                self.times.append(time)
            self.schema = schema
        except Exception:
            self.failed = True
            raise

    def _prepare_fields(
        self,
        point_fields: dict[str, npt.NDArray[np.float64]],
        cell_fields: dict[str, npt.NDArray[np.float64]],
    ) -> tuple[dict[tuple[str, str], npt.NDArray[np.float64]], _FieldSchema]:
        """Validate field arrays and their schema before storage."""
        schema: list[tuple[str, str, tuple[int, ...]]] | _FieldSchema
        prepared, schema = {}, []
        for location, fields, count in (
            ("Point", point_fields, self.npoints),
            ("Cell", cell_fields, self.ncells),
        ):
            for name, value in sorted(fields.items()):
                values = np.asarray(value)
                if not _valid_field_shape(name, values, count):
                    raise ValueError(
                        "VTKHDF fields require a name and (rows[,components]) real values"
                    )
                with np.errstate(over="ignore", invalid="ignore"):
                    values = np.asarray(values, dtype=np.float64)
                if not np.all(np.isfinite(values)):
                    raise ValueError("VTKHDF field values must be finite in float64 storage")
                prepared[location, name] = values
                schema.append((location, name, values.shape[1:]))
        schema = tuple(schema)
        if self.schema is not None and self.schema != schema:
            raise ValueError("VTKHDF field schema cannot change between frames")
        return prepared, schema

    def _write_field(
        self,
        root: h5py.Group,
        location: str,
        name: str,
        values: npt.NDArray[np.float64],
        k: int,
        replace_last: bool,
    ) -> None:
        """Store field rows and frame offset; leave NSteps unpublished."""
        fields, offsets = root[location + "Data"], root["Steps/" + location + "DataOffsets"]
        if self.schema is None:
            tail = values.shape[1:]
            compression = (
                dict(compression="gzip", compression_opts=self.gzip, shuffle=True)
                if self.gzip
                else {}
            )
            fields.create_dataset(
                name,
                shape=(0, *tail),
                maxshape=(None, *tail),
                chunks=(max(1, min(len(values), 65536)), *tail),
                dtype="<f8",
                **compression,
            )
            offsets.create_dataset(name, shape=(0,), maxshape=(None,), chunks=(128,), dtype="<i8")
        dataset = fields[name]
        if replace_last:
            start = int(offsets[name][k])
            if start + len(values) > dataset.shape[0]:
                raise ValueError("invalid last-frame storage span")
            dataset[start : start + len(values)] = values
        else:
            start = dataset.shape[0]
            dataset.resize((start + len(values), *values.shape[1:]))
            dataset[start:] = values
            offsets[name].resize((k + 1,))
            offsets[name][k] = start

    def close(self) -> None:
        self.closed = True


def _io_error_text(exc: Exception) -> str:
    """Keep cleanup notes when sharing errors across ranks."""
    return "\n".join((f"{type(exc).__name__}: {exc}", *getattr(exc, "__notes__", ())))


@overload
def collective_io(
    comm: Intracomm | None,
    label: str,
    action: Callable[[], _T],
    *,
    root_only: Literal[False] = False,
) -> _T: ...


@overload
def collective_io(
    comm: Intracomm | None, label: str, action: Callable[[], _T], *, root_only: bool
) -> _T | None: ...


def collective_io(
    comm: Intracomm | None, label: str, action: Callable[[], _T], *, root_only: bool = False
) -> _T | None:
    """Run local/root work; agree ordinary exceptions before another phase.

    Return the local action result, or None on a skipped rank. Under MPI
    all ranks call with matching root_only. An Exception raised by any
    action becomes a RuntimeError on every rank; BaseException
    interruptions remain the enclosing application's responsibility.
    """
    result, error = None, None
    rank = 0 if comm is None else comm.rank
    if not root_only or rank == 0:
        try:
            result = action()
        except Exception as exc:
            error = _io_error_text(exc)
    errors = [error] if comm is None else comm.allgather(error)
    if any(errors):
        details = "; ".join(f"rank {i}: {value}" for i, value in enumerate(errors) if value)
        raise RuntimeError(f"{label}: {details}")
    return result


def _run_cleanup(*actions: Callable[[], object]) -> None:
    """Try every action and retain later failures on the first error."""
    first = None
    for action in actions:
        try:
            action()
        except Exception as exc:
            if first is None:
                first = exc
            else:
                first.add_note("Additional cleanup failure: " + _io_error_text(exc))
    if first is not None:
        raise first


class ParallelVTKHDFOutput:
    """Collective physical-owner gather, bounded root-only async writing.

    No background thread accesses a live field or calls MPI. The next
    append or close drains the one outstanding frame and propagates its
    failure to every rank. Ghost copies never duplicate a physical output
    row.
    """

    def __init__(
        self,
        path: Path,
        mesh: GmshMesh,
        *,
        gzip: int = 4,
        asynchronous: bool = False,
        point_aliases: Mapping[str, bytes | str] | None = None,
    ) -> None:
        self.mesh, self.comm, self.path = mesh, mesh.comm, Path(path)
        self.rank, self.closed = mesh.comm.rank, False
        self.writer: VTKHDFOutput | None
        self.pool: ThreadPoolExecutor | None
        self.pending: Future[None] | None
        self.writer, self.pool, self.pending = None, None, None
        self.asynchronous = bool(asynchronous)
        self.times: list[float] = []

        def create() -> None:
            if mesh.reference is None:
                raise ValueError("the VTKHDF writer needs the global reference mesh on rank zero")
            self.writer = VTKHDFOutput(path, mesh.reference, gzip=gzip, point_aliases=point_aliases)
            if self.asynchronous:
                self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="imppy-vtkhdf")

        collective_io(self.comm, "VTKHDF initialization", create, root_only=True)

    def _drain(self) -> None:
        def drain() -> None:
            pending, self.pending = self.pending, None
            if pending is not None:
                pending.result()

        collective_io(self.comm, "VTKHDF previous frame", drain, root_only=True)

    def append(
        self,
        time: float,
        *,
        point_fields: dict[str, npt.NDArray[np.float64]],
        cell_fields: dict[str, npt.NDArray[Any]],
        replace_last: bool = False,
    ) -> None:
        """Gather local physical-owner rows; accept one frame for writing.

        In async mode, successful return means the detached frame is
        queued. The next append or close waits for it and agrees any write
        failure.
        """
        self._drain()
        payload, schema = collective_io(
            self.comm,
            "VTKHDF frame preparation",
            lambda: self._prepare_local_fields(time, point_fields, cell_fields, replace_last),
        )
        metadata = self.comm.allgather((float(time), schema, bool(replace_last)))
        collective_io(
            self.comm,
            "VTKHDF frame agreement",
            lambda: _require(
                all(record == metadata[0] for record in metadata),
                "ranks disagree on time/field schema",
            ),
        )
        received = self.comm.gather(payload, root=0)

        def publish() -> None:
            if self.writer is None or received is None:
                raise RuntimeError("rank zero needs the VTKHDF writer and gathered owner rows")
            points, cells = self._merge_owner_fields(schema, received)
            if self.pool is None:
                self.writer.append(
                    time, point_fields=points, cell_fields=cells, replace_last=replace_last
                )
            else:
                self.pending = self.pool.submit(
                    self.writer.append,
                    time,
                    point_fields=points,
                    cell_fields=cells,
                    replace_last=replace_last,
                )

        collective_io(self.comm, "VTKHDF frame publication", publish, root_only=True)
        if not replace_last:
            self.times.append(float(time))

    def _prepare_local_fields(
        self,
        time: float,
        point_fields: dict[str, npt.NDArray[np.float64]],
        cell_fields: dict[str, npt.NDArray[Any]],
        replace_last: bool,
    ) -> tuple[_OwnerRows, _FieldSchema]:
        """Validate local arrays and detach physical-owner rows."""
        mesh = self.mesh
        prepared: dict[str, _Fields] = {}
        schema: list[tuple[str, str, tuple[int, ...]]] = []
        if self.closed:
            raise RuntimeError("VTKHDF collective writer is closed")
        stamp = float(time)
        if not _valid_frame_time(stamp, self.times, replace_last):
            raise ValueError(
                "VTKHDF time must be finite; new frames must increase strictly and a "
                "last-frame refresh must match the existing last time"
            )
        for where, fields, count in (
            ("Point", point_fields, len(mesh.vertex_ids)),
            ("Cell", cell_fields, len(mesh.element_ids)),
        ):
            table = {}
            for name, values in sorted(fields.items()):
                value = np.asarray(values)
                if not _valid_field_shape(name, value, count):
                    raise ValueError("invalid rank-local VTKHDF field schema")
                chosen = value[mesh.owned_mask] if where == "Point" else value
                with np.errstate(over="ignore", invalid="ignore"):
                    stored = np.array(chosen, dtype=np.float64, copy=True, order="C")
                if not np.isfinite(stored).all():
                    raise ValueError("nonfinite authoritative output field in float64 storage")
                table[name] = stored
                schema.append((where, name, value.shape[1:]))
            prepared[where] = table
        # Indexing can fail locally. Finish it before agreeing to gather.
        return (mesh.vertex_ids[mesh.owned_mask], mesh.element_ids, prepared), tuple(schema)

    def _merge_owner_fields(
        self,
        schema: _FieldSchema,
        received: list[_OwnerRows],
    ) -> tuple[_Fields, _Fields]:
        """Require exactly one owner per row; restore canonical order."""
        mesh = self.mesh
        merged = {}
        seen = {
            "Point": np.zeros(mesh.global_vertices, dtype=bool),
            "Cell": np.zeros(mesh.global_cell_count, dtype=bool),
        }
        for where, name, tail in schema:
            merged[where, name] = np.empty((len(seen[where]), *tail))
        for point_ids, cell_ids, values in received:
            for where, ids in (("Point", point_ids), ("Cell", cell_ids)):
                ids = np.asarray(ids)
                if (
                    ids.ndim != 1
                    or ids.dtype.kind not in "iu"
                    or np.any(ids < 0)
                    or np.any(ids >= len(seen[where]))
                    or len(np.unique(ids)) != len(ids)
                    or np.any(seen[where][ids])
                ):
                    raise ValueError("duplicate/invalid physical output row ownership")
                seen[where][ids] = True
                for name, value in values[where].items():
                    merged[where, name][ids] = value
        if not all(np.all(rows) for rows in seen.values()):
            raise ValueError("physical output inventory has missing owner rows")
        points = {name: value for (where, name), value in merged.items() if where == "Point"}
        cells = {name: value for (where, name), value in merged.items() if where == "Cell"}
        return points, cells

    def close(self) -> None:
        if self.closed:
            return

        def close() -> None:
            actions = []
            if self.writer is not None:
                actions.append(self.writer.close)
            if self.pool is not None:
                actions.append(self.pool.shutdown)
            _run_cleanup(*actions)

        try:
            _run_cleanup(
                self._drain,
                lambda: collective_io(self.comm, "VTKHDF close", close, root_only=True),
            )
        finally:
            self.closed = True


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _json_values(value: object) -> object:
    """Keep unavailable values apart from infinite controller sentinels."""
    if isinstance(value, dict):
        return {key: _json_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_values(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _require_sampleable(solver: ExplicitSolver) -> None:
    if getattr(solver, "terminal_failure", None) is not None:
        raise RuntimeError("terminal solver failed; live state is unavailable for output")


def _report_block(
    stream: TextIO, text: str, previous: tuple[int, ...] | None = None
) -> tuple[int, ...]:
    """Append a text block, or replace its span, keeping later notes.

    Seek cookies come from the writer itself. Reopen its named file only
    for a terminal replacement; ordinary output remains append-only. Call
    on the physical file owner inside publication agreement.
    """
    tail = ""
    if previous is not None:
        stream.flush()
        if stream.readable():
            stream.seek(previous[1])
            tail = stream.read()
        else:
            with open(stream.name) as reader:
                reader.seek(previous[1])
                tail = reader.read()
        stream.seek(previous[0])
    start = stream.tell()
    stream.write(text)
    end = stream.tell()
    if previous is not None:
        stream.write(tail)
        stream.truncate()
    stream.flush()
    return start, end


class FrameSampler:
    """Project point fields with a lumped CG1 reference-volume measure.

    The selected quadrature rule supplies the same shape weights for each
    numerator and its denominator. MPI sums both before division. Nodal
    displacement and staggered velocity come directly from the physical
    fields. Stress and Mises use activity-weighted damaged stress, while
    the point history fields are projected with the reference measure.
    Material-hourglass hexahedra use their eight committed point states and
    equal V0/8 weights, including the reconstructed elastic field before
    promotion.
    """

    def __init__(self, solver: ExplicitSolver) -> None:
        self.solver = solver
        geometry = solver.geometry
        mesh = solver.mesh

        # Projection numerator and denominator use the selected integration
        # rule. Mechanical mass has a separate full rule and is not this
        # measure.
        def prepare() -> None:
            hourglass: HourglassRuntime | None = getattr(
                getattr(solver, "forces", None), "hourglass", None
            )
            self.material_hourglass = hourglass is not None and hourglass.mode == "material"
            self.hourglass_group = (
                hourglass.material_group()
                if hourglass is not None and self.material_hourglass
                else None
            )
            # Replace controlled HEX8 centroid samples by their eight
            # material points.
            self.source_points: npt.NDArray[np.int64] | None = None
            self.weights, self.cells, self.shapes = (
                geometry.weights,
                geometry.gp2el,
                geometry.shapes,
            )
            if self.hourglass_group is not None:
                from imppy.fem.material_hourglass_points import GAUSS, POINTS
                from imppy.fem.operators import _basis

                hourglass_group = self.hourglass_group
                non_hourglass_points = np.ones(geometry.n_gp, dtype=bool)
                non_hourglass_points[hourglass_group["points"]] = False
                self.source_points = np.r_[
                    np.flatnonzero(non_hourglass_points),
                    np.repeat(hourglass_group["points"], POINTS),
                ]
                self.hourglass_point_offset = int(np.count_nonzero(non_hourglass_points))
                self.cells = geometry.gp2el[self.source_points]
                self.weights = np.r_[
                    geometry.weights[non_hourglass_points],
                    np.repeat(hourglass_group["V0"] / POINTS, POINTS),
                ]
                hex_shape_values, _ = _basis("hexahedron", 0.5 * (GAUSS + 1.0))
                self.shapes = np.concatenate(
                    (
                        geometry.shapes[non_hourglass_points],
                        np.tile(hex_shape_values, (len(hourglass_group["cells"]), 1)),
                    )
                )
            self.rows = geometry.elverts[self.cells].ravel()
            self.denominator = np.zeros(geometry.n_vertices)
            np.add.at(self.denominator, self.rows, (self.weights[:, None] * self.shapes).ravel())

        collective_io(mesh.comm, "projection mass preparation", prepare)
        mesh.sum(self.denominator, components=1, forward=True)

    def sample(self) -> tuple[dict[str, npt.NDArray[np.float64]], dict[str, npt.NDArray[Any]]]:
        """Return local point/cell field dictionaries of an accepted state.

        Collective under MPI. Values have shape (rows,) or (rows,
        components), with point rows in local physical-vertex order,
        including ghosts, and cell rows in owned mesh-cell order. Some
        arrays view live solver data; pass them to the writer or copy them
        before advancing again.
        """
        _require_sampleable(self.solver)
        prepared = collective_io(
            self.solver.mesh.comm, "visualization local sampling", self._prepare
        )
        projection_numerators, eqp, damage, thermal, hourglass_fields = prepared
        solver = self.solver
        geometry = solver.geometry
        material = solver.material
        solver.mesh.sum(projection_numerators, components=len(projection_numerators), forward=True)
        projected = np.zeros_like(projection_numerators)
        np.divide(
            projection_numerators,
            self.denominator[None, :],
            out=projected,
            where=self.denominator[None, :] > 0.0,
        )
        point_fields = {
            "displacement": solver.displacement.values.T,
            "velocity_half": solver.velocity.values.T,
            "sigma6": projected[:6].T,
            "mises": projected[6],
            "eqp": projected[7],
            "damage": projected[8],
        }
        if thermal is not None:
            point_fields.update(temperature=projected[9], theta=projected[10])
        if solver.contact is not None:
            point_fields.update(solver.contact.visualization_fields())

        def mean_cell(value: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            integral = np.bincount(
                self.cells, weights=self.weights * value, minlength=geometry.n_cells
            )
            return np.asarray(integral / geometry.volumes, dtype=np.float64)

        cell_fields = {
            "body": solver.bodies,
            "material": solver.mesh.material_tags,
            "cell_active": material.cells.array,
            "projectile_instance": solver.mesh.instance_ids,
            "eqp_reference_mean": mean_cell(eqp),
            "damage_reference_mean": mean_cell(damage),
        }
        cell_fields.update(hourglass_fields)
        return point_fields, cell_fields

    def _material_hourglass_values(
        self,
        point_stress: npt.NDArray[np.float64],
        eqp: npt.NDArray[np.float64],
        damage: npt.NDArray[np.float64],
    ) -> tuple[npt.NDArray[np.float64], ...]:
        """Expand accepted centroid fields with material-hourglass points.

        Sample the committed eight-point state or reconstruct its elastic
        field before promotion. This does not advance the constitutive
        model.
        """
        hourglass_group = self.hourglass_group
        if hourglass_group is None or self.source_points is None:
            raise RuntimeError("material-hourglass projection needs the prepared point map")
        runtime = hourglass_group["runtime"]
        if runtime is None:
            raise RuntimeError("material-hourglass projection needs the material runtime")
        material = self.solver.material
        if runtime.trial is not None or getattr(material, "_pending", False):
            raise RuntimeError(
                "material-hourglass visualization requires an accepted material state"
            )
        from imppy.fem.fields import as_array

        state = runtime.state
        centroid_points = hourglass_group["points"]
        pressure = as_array(material.history.p.vec)[centroid_points]
        point_sigma6, promoted = runtime.published(pressure)
        dormant = np.flatnonzero(~promoted)
        if len(dormant):
            centroid = np.column_stack(
                [
                    as_array(getattr(material.history, name).vec)[centroid_points[dormant]]
                    for name in ("s11", "s22", "s33", "s12", "s23", "s13")
                ]
            )
            deviator, fluctuation = runtime.dormant_point_deviator(
                centroid, state["S"][dormant], state["A"][dormant]
            )
            degradation = (
                1.0 - damage[centroid_points[dormant]]
                if material.runtime.cfg.limits.enable_damage
                else np.ones(len(dormant))
            )
            point_pressure = pressure[dormant, None] + fluctuation
            tensile = np.maximum(point_pressure, 0.0)
            point_sigma6[dormant] = degradation[:, None, None] * deviator
            point_sigma6[dormant, :, :3] += (
                degradation[:, None] * tensile + (point_pressure - tensile)
            )[:, :, None]
        point_eqp = np.repeat(eqp[centroid_points, None], 8, axis=1)
        point_damage = np.repeat(damage[centroid_points, None], 8, axis=1)
        point_eqp[promoted] = state["eqp"][promoted]
        point_damage[promoted] = state["D"][promoted]
        point_stress = point_stress[self.source_points].copy()
        eqp, damage = eqp[self.source_points], damage[self.source_points]
        from imppy.fem.material_hourglass_points import voigt_to_tensor

        point_stress[self.hourglass_point_offset :] = voigt_to_tensor(
            point_sigma6, engineering=False
        ).reshape(-1, 3, 3)
        eqp[self.hourglass_point_offset :] = point_eqp.ravel()
        damage[self.hourglass_point_offset :] = point_damage.ravel()
        return point_stress, eqp, damage

    def _prepare(
        self,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        AdiabaticState | None,
        dict[str, npt.NDArray[np.float64]],
    ]:
        """Sample accepted point values; assemble projection numerators."""
        solver = self.solver
        geometry = solver.geometry
        material = solver.material
        cell_activity = material.cells.array[self.cells]
        point_stress = material.cauchy_stress()
        eqp = material.history.eqp.vec.NumPy()
        damage = material.history.damage.vec.NumPy()
        if self.hourglass_group is not None:
            point_stress, eqp, damage = self._material_hourglass_values(point_stress, eqp, damage)
        stress_components, mises = self._stress_values(point_stress, cell_activity)
        values = [stress_components, mises[:, None], eqp[:, None], damage[:, None]]
        thermal = material.runtime.thermal
        if thermal is not None:
            values.extend((thermal.temperature[:, None], thermal.theta()[:, None]))
        data = np.column_stack(values)
        projection_numerators = np.zeros((data.shape[1], geometry.n_vertices))
        for component in range(data.shape[1]):
            np.add.at(
                projection_numerators[component],
                self.rows,
                ((self.weights * data[:, component])[:, None] * self.shapes).ravel(),
            )
        hourglass_fields = self._hourglass_cell_fields(
            geometry, stress_components, mises, eqp, damage
        )
        return projection_numerators, eqp, damage, thermal, hourglass_fields

    def _stress_values(
        self, point_stress: npt.NDArray[np.float64], cell_activity: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], ...]:
        """Return activity-weighted stress components and von Mises stress.

        point_stress contains Cauchy tensors at sampling points. The
        Cartesian diagonal components give mean_stress for the deviatoric
        calculation.
        """
        stress = np.zeros((len(self.weights), 3, 3))
        active_points = cell_activity > 0.0
        stress[active_points] = (
            point_stress[active_points] * cell_activity[active_points, None, None]
        )
        stress_components = np.column_stack(
            [stress[:, i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))]
        )
        deviatoric_stress = stress.copy()
        diagonal = np.arange(3)
        normal_stress = stress[:, diagonal, diagonal]
        with np.errstate(over="ignore"):
            mean_stress = (
                normal_stress[:, 0] / 3.0 + normal_stress[:, 1] / 3.0 + normal_stress[:, 2] / 3.0
            )
        extreme = ~np.isfinite(mean_stress)
        if np.any(extreme):
            # Center before summing: the extrema straddle zero, and a
            # hydrostatic row has exactly zero centered values.
            values = normal_stress[extreme]
            center = values.min(axis=1) / 2.0 + values.max(axis=1) / 2.0
            centered = values - center[:, None]
            mean_stress[extreme] = center + np.sum(centered / 3.0, axis=1)
        hydrostatic = (normal_stress[:, 0] == normal_stress[:, 1]) & (
            normal_stress[:, 0] == normal_stress[:, 2]
        )
        mean_stress[hydrostatic] = normal_stress[hydrostatic, 0]
        deviatoric_stress[:, diagonal, diagonal] -= mean_stress[:, None]
        scale = np.max(np.abs(deviatoric_stress), axis=(1, 2), initial=0.0)
        normalized = np.zeros_like(deviatoric_stress)
        np.divide(
            deviatoric_stress,
            scale[:, None, None],
            out=normalized,
            where=scale[:, None, None] > 0.0,
        )
        mises = scale * np.sqrt(1.5 * np.sum(normalized * normalized, axis=(1, 2)))
        return stress_components, mises

    def _hourglass_cell_fields(
        self,
        geometry: Geometry,
        stress_components: npt.NDArray[np.float64],
        mises: npt.NDArray[np.float64],
        eqp: npt.NDArray[np.float64],
        damage: npt.NDArray[np.float64],
    ) -> dict[str, npt.NDArray[np.float64]]:
        """Prepare eight-point material-hourglass fields of fixed width."""
        hourglass_fields = {}
        if self.material_hourglass:
            # Fixed component widths on every rank, including empty, wedge,
            # tetrahedron and rigid-projectile partitions. Count=0 marks
            # rows without this model; their point payload is a zero
            # placeholder.
            hourglass_fields = {
                "material_hourglass_point_count": np.zeros(geometry.n_cells),
                "material_hourglass_promoted": np.zeros(geometry.n_cells),
                "material_hourglass_sigma6": np.zeros((geometry.n_cells, 48)),
                "material_hourglass_mises": np.zeros((geometry.n_cells, 8)),
                "material_hourglass_eqp": np.zeros((geometry.n_cells, 8)),
                "material_hourglass_damage": np.zeros((geometry.n_cells, 8)),
            }
            if self.hourglass_group is not None:
                hourglass_group = self.hourglass_group
                cells = hourglass_group["cells"]
                point_offset = self.hourglass_point_offset
                hourglass_fields["material_hourglass_point_count"][cells] = 8
                runtime = hourglass_group["runtime"]
                if runtime is None:
                    raise RuntimeError("material-hourglass projection needs the material runtime")
                hourglass_fields["material_hourglass_promoted"][cells] = runtime.state["promoted"]
                hourglass_fields["material_hourglass_sigma6"][cells] = stress_components[
                    point_offset:
                ].reshape(-1, 48)
                for name, value in (("mises", mises), ("eqp", eqp), ("damage", damage)):
                    hourglass_fields["material_hourglass_" + name][cells] = value[
                        point_offset:
                    ].reshape(-1, 8)
        return hourglass_fields


_SOURCE_SUFFIXES = {".py", ".sh", ".cmake", ".cpp", ".h", ".hpp", ".tpp"}
_SOURCE_RESOURCES = {
    "config_defaults.json",
    "config_public.json",
    "materials.json",
    "CMakeLists.txt",
    "PROVENANCE.json",
    "LICENSE",
    "COPYING",
    "NOTICE",
    "THIRD_PARTY_NOTICES.md",
    "LDL_License.txt",
    "LGPL-2.1.txt",
}


def _archive_exclusions(directory: str, names: list[str]) -> set[str]:
    """Keep package sources and notices, skipping local build products."""
    root = Path(directory)
    excluded = set()
    for name in names:
        path = root / name
        if (
            name.startswith((".", "cpython-"))
            or name in {"__pycache__", "build", "_local"}
            or path.is_symlink()
        ):
            excluded.add(name)
        elif (
            not path.is_dir()
            and name not in _SOURCE_RESOURCES
            and path.suffix not in _SOURCE_SUFFIXES
        ):
            excluded.add(name)
    return excluded


def archive_inputs(
    cfg: Config,
    directory: Path,
    manifest: dict[str, object],
    *,
    driver: str | None = None,
) -> None:
    """Archive inputs/setup on root; disabled source archives skip imppy/.

    manifest is the caller's run-setup dictionary, updated here with
    archive metadata and written to run_setup.json. The CLI supplies the
    resolved configuration in that dictionary; API callers supply their own
    metadata. driver is an API caller's script, archived beside the
    package; the CLI driver (imppy/driver.py) travels with the package and
    passes none. Full console mode also writes effective_config.json from
    cfg.
    """
    from imppy.config import resolved_config_dict
    from imppy.config_layout import validate_output_destination

    directory = validate_output_destination(cfg, directory)
    shutil.copy2(cfg.materials.catalogue_path, directory / Path(cfg.materials.catalogue_path).name)
    if cfg.output.console == "full":
        (directory / "effective_config.json").write_text(
            json.dumps(resolved_config_dict(cfg), indent=2, allow_nan=False) + "\n"
        )
    archived = [Path(cfg.materials.catalogue_path).name]
    if cfg.output.archive_sources:
        if driver is not None:
            shutil.copy2(driver, directory / Path(driver).name)
            archived.append(Path(driver).name)
        shutil.copytree(
            cfg.provenance.src_dir,
            directory / "imppy",
            ignore=_archive_exclusions,
        )
        archived.append("imppy/")
        # This field covers first-party code. Bundled libraries retain
        # their own notices in the archive.
        manifest["source_license"] = "LGPL-3.0-or-later"
    manifest.update(archived_sources=archived, source_archive_enabled=cfg.output.archive_sources)
    text = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    (directory / "run_setup.json").write_text(text)


class RunOutput:
    """Write accepted-state history/visualization when the caller observes.

    The caller schedules observations and calls step() after each accepted
    increment for optional timestep records. This owner does not advance
    the solver, close endpoint work or produce the CLI's terminal
    assessments. All ranks participate in construction, step(), observe()
    and close().
    """

    def __init__(
        self,
        cfg: Config,
        solver: ExplicitSolver,
        directory: Path,
        *,
        event_timers: EventTimers | None = None,
        monitor: SimulationMonitor | None = None,
    ) -> None:
        self.cfg, self.solver, self.directory = cfg, solver, Path(directory)
        self.comm, self.rank = solver.mesh.comm, solver.mesh.comm.rank
        self.history: TextIO | None
        self.channels: TextIO | None
        self.history, self.channels = None, None
        self.channel_buffer: list[str] = []
        self.event_timers = event_timers
        self.writer = self.sampler = None
        self.closed = False
        self.last_observation: tuple[int, float] | None = None
        self.history_span: tuple[int, ...] | None = None
        self.monitor = monitor

        def open_streams() -> None:
            self.history = (self.directory / "history.jsonl").open("x")
            if cfg.output.timestep_channels:
                self.channels = (self.directory / "timestep_terms.jsonl").open("x")

        try:
            collective_io(self.comm, "report stream initialization", open_streams, root_only=True)
            if cfg.output.vtk:
                # FrameSampler owns preparation agreement before its mesh
                # sum.
                self.sampler = FrameSampler(solver)
                self.writer = ParallelVTKHDFOutput(
                    self.directory / "impact.vtkhdf",
                    solver.mesh,
                    gzip=cfg.output.vtkhdf_gzip,
                    asynchronous=cfg.output.vtk_async,
                    point_aliases={"u": "displacement"},
                )
        except Exception as failure:
            try:
                collective_io(
                    self.comm,
                    "failed report initialization cleanup",
                    self._close_streams,
                    root_only=True,
                )
            except Exception as error:
                failure.add_note(str(error))
            raise

    def _close_streams(self) -> None:
        _run_cleanup(
            self._flush_channels,
            *(stream.close for stream in (self.history, self.channels) if stream is not None),
        )

    def step(self) -> None:
        """Record consumed timestep terms after a successful advance.

        This does not advance time or request a visualization frame.
        """
        if self.closed:
            raise RuntimeError("run output is closed")
        _require_sampleable(self.solver)
        if self.cfg.output.timestep_channels:

            def record() -> None:
                channels = getattr(self.solver, "last_channels", None)
                if channels is None:
                    raise RuntimeError("timestep output requires the consumed selection channels")
                self.channel_buffer.append(json.dumps(_json_values(channels), allow_nan=False))
                if len(self.channel_buffer) >= 1000:
                    self._flush_channels()

            collective_io(self.comm, "timestep channel publication", record, root_only=True)

    def _flush_channels(self) -> None:
        if self.channel_buffer:
            if self.channels is None:
                raise RuntimeError("buffered timestep terms require an open channel stream")
            self.channels.write("\n".join(self.channel_buffer) + "\n")
            self.channel_buffer.clear()
            self.channels.flush()

    def observe(
        self, *, on_root: Callable[..., Any] | None = None, replace_last: bool = False
    ) -> HistoryRow:
        """Publish the accepted monitor row and request a frame if enabled.

        replace_last refreshes the same already-observed endpoint after
        finish(), including text accounts and the existing visualization
        frame. The monitor streams are written before the VTKHDF frame. The
        writer maintains its own completed-step count. An optional
        presentation callback receives this detached row on rank zero
        inside the existing publication agreement; it must not enter MPI or
        mutate the solver.
        """
        if self.closed:
            raise RuntimeError("run output is closed")
        _require_sampleable(self.solver)
        key = (int(self.solver.step), float(self.solver.time))
        if replace_last and (not self.solver.finished or key != self.last_observation):
            raise ValueError("terminal refresh requires the last observed accepted step")
        if self.monitor is not None:
            self.monitor.observe(replace_last=replace_last)
        row = self.solver.observation()
        if self.cfg.output.contact_diagnostics:
            contact_runtime = self.solver.contact.runtime
            contact_accounting = contact_runtime.accounting
            engine = contact_runtime.engine
            surface_counts = (
                engine.surface_events
                if engine is not None and engine.surface is not None
                else contact_runtime.topo.surface_events
                if contact_runtime.topo.adjacency is not None
                else {}
            )
            nodal_mass = self.solver.mass.physical[
                : self.solver.mesh.global_vertices
                if self.comm.size == 1
                else len(self.solver.mesh.vertex_ids)
            ]
            orphan_node_count = int(
                np.count_nonzero((nodal_mass == 0.0) & self.solver.mesh.owned_mask)
            )
            orphan_node_count = self.comm.allreduce(orphan_node_count)
            row["contact_diagnostics"] = dict(
                contact_work_quadrature_indicator=float(contact_accounting.trunc_abs_cum),
                pair_release_beyond_offset_count=int(contact_accounting.deact_overlap_cum),
                pair_release_within_offset_count=int(contact_accounting.deact_overlap_passive_cum),
                separation_closure_count=int(contact_accounting.sep_events_cum),
                surface_update_closure_count=int(surface_counts.get("pairs_closed", 0)),
                orphan_node_count=orphan_node_count,
            )

        def write() -> None:
            if self.history is None:
                raise RuntimeError("rank zero needs the history stream for publication")
            self.history_span = _report_block(
                self.history,
                json.dumps(_json_values(row), allow_nan=False) + "\n",
                self.history_span if replace_last else None,
            )
            self._flush_channels()
            if on_root is not None:
                on_root(row)

        def publish() -> tuple[ParallelVTKHDFOutput, FrameSampler] | None:
            # Agree on readiness before sampling enters collectives.
            frame = None
            if self.cfg.output.vtk:
                if self.writer is None or self.sampler is None:
                    raise RuntimeError("visualization output requires a writer and a frame sampler")
                frame = self.writer, self.sampler
            if self.rank == 0:
                write()
            return frame

        frame = collective_io(self.comm, "monitor publication", publish)
        if frame is not None:
            writer, sampler = frame
            points, cells = sampler.sample()
            writer.append(
                self.solver.time, point_fields=points, cell_fields=cells, replace_last=replace_last
            )
        self.last_observation = key
        return row

    def _write_cell_plastic_work(self) -> None:
        """Sum committed point plastic work per cell [J] and save it."""
        solver = self.solver
        material = solver.material
        geometry = solver.geometry
        point_plastic_work = material.runtime.point_work[0]
        cell_plastic_work = (
            np.bincount(geometry.gp2el, weights=point_plastic_work, minlength=geometry.n_cells)
            if point_plastic_work is not None
            else np.zeros(geometry.n_cells)
        )
        reference_vertices = np.full((geometry.n_cells, 8, 3), np.nan)
        for cell, vertex_count in enumerate(geometry.nvert):
            reference_vertices[cell, :vertex_count] = geometry.reference_coordinates[
                geometry.elverts[cell, :vertex_count]
            ]
        np.savez(
            self.directory / f"plastic_cells_rank{self.rank}.npz",
            work=cell_plastic_work,
            active=material.cells.array.copy(),
            body=solver.bodies.copy(),
            material=solver.mesh.material_tags.copy(),
            vertices=reference_vertices,
            element_ids=solver.mesh.element_ids,
            time=float(solver.time),
        )

    def close(self, *, accepted_state: bool = True) -> None:
        """Drain published frames; sample live tail owners if committed.

        A terminal driver failure can leave the current numerical owners
        inside a refused trial. Detached frames and already buffered rows
        still belong to accepted observations; plastic/contact tail
        rewrites do not.
        """
        if self.closed:
            return
        accepted_state = accepted_state and getattr(self.solver, "terminal_failure", None) is None
        actions: list[Callable[[], object]] = []
        if self.writer is not None:
            actions.append(self.writer.close)
        if self.monitor is not None:
            actions.append(self.monitor.close)
        if accepted_state and self.cfg.output.plastic_cells:
            actions.append(
                lambda: collective_io(
                    self.comm, "plastic cell output", self._write_cell_plastic_work
                )
            )
        timers = self.event_timers
        if timers is not None:
            actions.append(
                lambda: collective_io(
                    self.comm,
                    "event timers output",
                    lambda: timers.write(self.directory / f"event_timers_rank{self.rank:03d}.npz"),
                )
            )
        if accepted_state and self.solver.contact is not None:
            record = self.solver.contact.runtime.record
            if record is not None:
                actions.append(
                    lambda: collective_io(self.comm, "contact witness output", record.write)
                )

        actions.append(
            lambda: collective_io(
                self.comm, "report stream close", self._close_streams, root_only=True
            )
        )
        try:
            _run_cleanup(*actions)
        finally:
            self.closed = True
