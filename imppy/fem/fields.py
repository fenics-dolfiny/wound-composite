"""Physical nodal fields, owner/ghost exchange and zero-copy vector access.

Nodal fields share one physical value across mixed cell types. DOLFINx
functions can mirror that value. Array adapters also support compact
contact storage through the same vector-access protocol.

Use as_array(field.vec) to obtain a storage view. Registered vectors retain
cached views whose shape and flags must stay fixed while in use. If an
owner replaces a registered buffer, it must refresh register_views before
access; existing views still refer to the previous buffer.
"""

from __future__ import annotations

from collections.abc import Callable
from numbers import Integral
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.mpi import distributed as ds

if TYPE_CHECKING:
    from collections.abc import Mapping

    from dolfinx.fem.function import Constant, Function
    from mpi4py.MPI import Intracomm, Request
    from ufl.core.expr import Expr

    from imppy.geometry.mesh import GmshMesh
    from imppy.mpi.parallel import PhysicalVector

    _Expression = Function | Expr | float
    _InterpolationInput = Mapping[str, _Expression | tuple[_Expression, ...] | list[_Expression]]


class NumpyVec:
    """Array adapter for as_array; NumPy() returns its live storage."""

    __slots__ = ("_a",)

    def __init__(self, a: npt.NDArray[np.float64]) -> None:
        self._a = a

    def FV(self) -> NumpyVec:
        return self

    def NumPy(self) -> npt.NDArray[np.float64]:
        return self._a


class SerialField:
    """Compact field whose vec storage is read through as_array."""

    __slots__ = ("vec",)

    def __init__(self, a: npt.NDArray[np.float64]) -> None:
        self.vec = NumpyVec(a)


class SerialCells:
    """Contact's minimal cell-support protocol (h1 None if immutable)."""

    __slots__ = ("h1",)

    def __init__(self, a: npt.NDArray[Any]) -> None:
        self.h1 = None if a is None else SerialField(a)


# Cache one view per persistent vector. Strong references prevent identity
# reuse while an entry exists. Register after setup; transient vectors
# should not enter this process-level cache because it retains their
# storage.
_VIEWS: dict[int, tuple[object, npt.NDArray[np.float64]]] = {}


def register_views(*fields: ArrayField | SerialField | ArrayVector | NumpyVec | None) -> None:
    """Register or refresh buffer views for persistent fields/vectors.

    Refreshing an entry does not rebind views already held by other owners.
    """
    for field in fields:
        if field is None:
            continue
        vec = field.vec if hasattr(field, "vec") else field
        _VIEWS[id(vec)] = (vec, vec.FV().NumPy())


def as_array(vec: ArrayVector | NumpyVec) -> npt.NDArray[np.float64]:
    """Return the registered view, or else the current NumPy view.

    Registered-buffer replacement is not detected here; the owner refreshes
    its entry with register_views after changing storage.
    """
    entry = _VIEWS.get(id(vec))
    if entry is not None and entry[0] is vec:
        return entry[1]
    return vec.FV().NumPy()


_WIRE_INTEGER_TYPES = (
    int,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.longlong,
    np.ulonglong,
)
_MAX_WIRE_WIDTH = np.iinfo(np.int64).max


def _component_count(components: int) -> int:
    """Reject custom conversions before ranks agree on the width."""
    if type(components) not in _WIRE_INTEGER_TYPES or not 1 <= components <= _MAX_WIRE_WIDTH:
        raise ValueError("component count must be a positive integer")
    return int(components)


def _request_slots(count: int) -> list[Request]:
    """Reserve one slot per request before communication starts."""
    from mpi4py import MPI

    return [MPI.REQUEST_NULL] * count


def _valid_physical_storage(array: npt.NDArray[np.float64], width: int, count: int) -> bool:
    """Check for the common writable component-major wire layout."""
    return (
        isinstance(array, np.ndarray)
        and array.dtype == np.float64
        and array.flags.c_contiguous
        and array.flags.writeable
        and array.shape in ((width * count,), (width, count))
    )


def _finite_owned(view: npt.NDArray[np.float64], owned: npt.NDArray[np.bool_]) -> bool | np.bool_:
    """Check authoritative values without gathering a float copy."""
    if not owned.any():
        return True
    finite = np.isfinite(view)
    finite |= ~owned[None, :]
    return finite.all()


class _PhysicalWorkspace:
    """Two reciprocal payload families, sized to the largest used width."""

    __slots__ = (
        "_buffers",
        "capacity",
        "forward_posts",
        "forward_receives",
        "forward_sends",
        "requests",
        "sum_posts",
        "sum_receives",
        "sum_sends",
        "sum_storage",
        "width",
    )

    def __init__(
        self,
        capacity: int,
        routes: tuple[tuple[int, npt.NDArray[np.int64], npt.NDArray[np.int64]], ...],
        sum_count: int,
    ) -> None:
        self.capacity, self.width = capacity, 0
        self.sum_storage = np.empty((capacity, sum_count))
        self._buffers = tuple(
            (
                peer,
                ghosts,
                owners,
                np.empty((capacity, len(ghosts))) if len(ghosts) else None,
                np.empty((capacity, len(owners))) if len(owners) else None,
            )
            for peer, ghosts, owners in routes
        )
        self.activate(capacity)
        # Both directions post exactly one request per nonempty route.
        self.requests = _request_slots(len(self.forward_posts))

    def activate(self, width: int) -> None:
        if self.width == width:
            return
        forward_sends, sum_sends, forward_receives, sum_receives = [], [], [], []
        forward_posts, sum_posts = [], []
        for peer, ghosts, owners, ghost_storage, owner_storage in self._buffers:
            if ghost_storage is not None:
                buffer = ghost_storage[:width]
                forward_receives.append((ghosts, buffer))
                sum_sends.append((ghosts, buffer))
                forward_posts.append((True, peer, buffer))
                sum_posts.append((False, peer, buffer))
            if owner_storage is not None:
                buffer = owner_storage[:width]
                forward_sends.append((owners, buffer))
                sum_receives.append((owners, buffer))
                forward_posts.append((False, peer, buffer))
                sum_posts.append((True, peer, buffer))
        # Publish view metadata only after preparation succeeds. Prefix
        # rows remain contiguous; both directions share the same payload
        # storage.
        sum_posts.sort(key=lambda row: (row[1], not row[0]))
        (
            self.forward_sends,
            self.sum_sends,
            self.forward_receives,
            self.sum_receives,
            self.forward_posts,
            self.sum_posts,
        ) = (
            tuple(forward_sends),
            tuple(sum_sends),
            tuple(forward_receives),
            tuple(sum_receives),
            tuple(forward_posts),
            tuple(sum_posts),
        )
        self.width = width


class ArrayVector:
    """Hold writable contiguous float64 storage for the shared vector API.

    ``NumPy()`` returns the live array. Assignment through ``data`` copies
    values into that storage and requires the same shape.
    """

    __slots__ = ("_array",)

    def __init__(self, values: npt.ArrayLike) -> None:
        array = np.asarray(values)
        if array.dtype != np.float64 or array.ndim != 1 or not array.flags.c_contiguous:
            raise ValueError("ArrayVector needs a contiguous one-dimensional float64 array")
        if not array.flags.writeable:
            raise ValueError("ArrayVector storage must be writable")
        self._array: npt.NDArray[np.float64] = array

    def FV(self) -> ArrayVector | PhysicalVector:
        return self

    def NumPy(self) -> npt.NDArray[np.float64]:
        return self._array

    def CreateVector(self) -> ArrayVector:
        return type(self)(np.zeros_like(self._array))

    @property
    def data(self) -> ArrayVector:
        return self

    @data.setter
    def data(self, other: ArrayVector | npt.ArrayLike) -> None:
        values = other.FV().NumPy() if hasattr(other, "FV") else np.asarray(other)
        if values.shape != self._array.shape:
            raise ValueError("array-vector assignment has a different shape")
        self._array[:] = values

    @property
    def size(self) -> int:
        return self._array.size

    def __len__(self) -> int:
        return len(self._array)

    def __getitem__(self, key: int) -> np.float64:
        value: np.float64 = self._array[key]
        return value

    def __setitem__(self, key: slice | int, value: float) -> None:
        self._array[key] = value


class ArrayField:
    """Point-state field backed by writable NumPy vector storage."""

    __slots__ = ("name", "vec")

    def __init__(self, values: npt.NDArray[np.float64], name: str = "") -> None:
        self.vec = ArrayVector(values)
        self.name = str(name)


class PhysicalExchange:
    """Sparse physical-node SUM/INSERT, independent of submesh DOF owners.

    Only small admission records are globally agreed during an operation.
    Numerical payloads travel solely along the cached owner/ghost routes.
    The private communicator isolates these tags from the contact engine.
    Construction, exchanges and close are collective on the supplied
    communicator: all ranks must use the same call order and component
    count, and the same forward flag for SUM, including ranks with no local
    nodes. Garbage collection never frees MPI.
    """

    def __init__(
        self, comm: Intracomm | None, vertex_ids: npt.ArrayLike, owner_ranks: npt.ArrayLike
    ) -> None:
        self.comm = comm.Dup() if comm is not None else None
        self.rank = 0 if self.comm is None else self.comm.rank
        self.size = 1 if self.comm is None else self.comm.size
        self.closed = False
        self._workspace_cache: _PhysicalWorkspace | None = None
        error = None
        try:
            self.vertex_ids = np.asarray(vertex_ids, dtype=np.int64)
            # Validate before narrowing: an out-of-range owner must not
            # wrap into a valid rank when converted to the cached int32
            # storage.
            owners = np.asarray(owner_ranks, dtype=np.int64)
            if (
                self.vertex_ids.ndim != 1
                or owners.shape != self.vertex_ids.shape
                or np.any(self.vertex_ids < 0)
                or np.any(np.diff(self.vertex_ids) <= 0)
                or np.any(owners < 0)
                or np.any(owners >= self.size)
            ):
                raise ValueError("invalid unique physical vertices or node owners")
            self.owner_ranks = owners.astype(np.int32)
            self.owned_mask = self.owner_ranks == self.rank
            self.ghost_rows = [
                np.flatnonzero(self.owner_ranks == peer)
                if peer != self.rank
                else np.empty(0, dtype=np.int64)
                for peer in range(self.size)
            ]
            requests = [self.vertex_ids[rows].copy() for rows in self.ghost_rows]
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        try:
            self._agree(error)
        except ValueError:
            # _agree raises this refusal only after all ranks have agreed
            # it.
            self.close()
            raise
        incoming = requests if self.comm is None else self.comm.alltoall(requests)
        error = None
        try:
            self.owner_rows = []
            for ids in incoming:
                ids = np.asarray(ids, dtype=np.int64)
                positions = np.searchsorted(self.vertex_ids, ids)
                if (
                    np.any(positions >= len(self.vertex_ids))
                    or not np.array_equal(self.vertex_ids[positions], ids)
                    or np.any(~self.owned_mask[positions])
                ):
                    raise ValueError("a physical ghost requested an absent or unowned vertex")
                self.owner_rows.append(positions)
            # Mesh ownership is fixed for this exchange's lifetime. Contact
            # task migration changes neither routes nor their SUM order.
            for rows in (*self.ghost_rows, *self.owner_rows):
                rows.setflags(write=False)
            self._routes = tuple(
                (peer, ghosts, owners)
                for peer, (ghosts, owners) in enumerate(zip(self.ghost_rows, self.owner_rows))
                if len(ghosts) or len(owners)
            )
            self._sum_rows = (
                np.unique(np.concatenate([rows for _, _, rows in self._routes]))
                if self._routes
                else np.empty(0, dtype=np.int64)
            )
            self._peer_sum_positions = tuple(
                np.searchsorted(self._sum_rows, rows) for _, _, rows in self._routes if len(rows)
            )
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        try:
            self._agree(error)
        except ValueError:
            self.close()
            raise

    def _agree(self, error: str | None, components: int | None = None) -> None:
        if self.comm is not None:
            from mpi4py import MPI

            # None is distinct from every valid positive component count.
            # Uncommon metadata keeps its original object/diagnostic path;
            # never truncate integers or invoke a custom __int__ here.
            width, diagnostic = 0, False
            if error is not None and type(error) is not str:
                diagnostic = True
            elif error:
                diagnostic = True
            if components is not None:
                if type(components) in _WIRE_INTEGER_TYPES:
                    candidate = int(components)
                    if 1 <= candidate <= _MAX_WIRE_WIDTH:
                        width = candidate
                    else:
                        diagnostic = True
                else:
                    diagnostic = True
            offered = np.array([int(diagnostic), width, -width], dtype=np.int64)
            agreed = np.empty(3, dtype=np.int64)
            self.comm.Allreduce([offered, MPI.INT64_T], [agreed, MPI.INT64_T], op=MPI.MAX)
            if not agreed[0] and agreed[1] == -agreed[2]:
                return
        records = (
            [(error, components)] if self.comm is None else self.comm.allgather((error, components))
        )
        problems = [str(message) for message, _ in records if message]
        widths = {width for _, width in records}
        if problems or len(widths) != 1:
            raise ValueError(
                "physical exchange refused: "
                + ("; ".join(problems) if problems else "component counts differ across ranks")
            )

    def _workspace(self, width: int) -> _PhysicalWorkspace:
        workspace = self._workspace_cache
        if workspace is None or workspace.capacity < width:
            # Complete allocation before replacing the previous scratch. A
            # failed rank retains its old workspace for the next valid
            # call.
            workspace = _PhysicalWorkspace(width, self._routes, len(self._sum_rows))
            self._workspace_cache = workspace
        else:
            workspace.activate(width)
        return workspace

    def _prepare(
        self, values: npt.NDArray[np.float64], components: int, *, owned_only: bool = False
    ) -> tuple[npt.NDArray[np.float64], _PhysicalWorkspace | None]:
        if self.closed:
            # close is collective; its communicator has already been freed.
            raise ValueError("physical exchange refused: exchange is closed")
        error, workspace, width = None, None, None
        try:
            width = _component_count(components)
            array = values
            if not _valid_physical_storage(array, width, len(self.vertex_ids)):
                raise ValueError("storage must be writable contiguous component-major float64")
            view = array.reshape(width, len(self.vertex_ids))
            finite = (
                _finite_owned(view, self.owned_mask) if owned_only else np.all(np.isfinite(view))
            )
            if not finite:
                raise ValueError("nonfinite authoritative physical-field input")
            if self.comm is not None:
                workspace = self._workspace(width)
                sends = workspace.forward_sends if owned_only else workspace.sum_sends
                for rows, buffer in sends:
                    # Route rows were admitted once at construction. 'clip'
                    # avoids np.take's additional temporary for bounds
                    # errors; no index here is negative or outside the
                    # fixed node map.
                    np.take(view, rows, axis=1, out=buffer, mode="clip")
        except (TypeError, ValueError, MemoryError, OverflowError) as exc:
            error = str(exc) or type(exc).__name__
        # Agree schema, finite input, allocation and packing failures
        # before posting any point-to-point request. Scratch may change;
        # fields do not.
        self._agree(error, width)
        return view, workspace

    def forward(
        self, values: npt.NDArray[np.float64], *, components: int = 3
    ) -> npt.NDArray[np.float64]:
        """Insert the unique owner's value into each ghost copy."""
        view, workspace = self._prepare(values, components, owned_only=True)
        if workspace is not None:
            self._insert(view, workspace)
        return values

    def _exchange_payload(
        self,
        requests: list[Request],
        posts: tuple[tuple[bool, int, npt.NDArray[np.float64]], ...],
        tag: int,
    ) -> None:
        """Complete the caller's ordered sparse requests."""
        from mpi4py import MPI

        if self.comm is None:
            if posts:
                raise ValueError("physical exchange requires a communicator for peer routes")
            return
        for index, (receive, peer, buffer) in enumerate(posts):
            requests[index] = (
                self.comm.Irecv(buffer, source=peer, tag=tag)
                if receive
                else self.comm.Isend(buffer, dest=peer, tag=tag)
            )
        MPI.Request.Waitall(requests)

    def _insert(self, view: npt.NDArray[np.float64], workspace: _PhysicalWorkspace) -> None:
        self._exchange_payload(workspace.requests, workspace.forward_posts, 4301)
        for rows, buffer in workspace.forward_receives:
            view[:, rows] = buffer

    def forward_pair(
        self,
        first: npt.NDArray[np.float64],
        second: npt.NDArray[np.float64],
        *,
        components: int = 3,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Publish two equal-width fields with one admission and payload.

        Only neighbor payloads are packed. Both complete local fields
        retain their own storage, and neither field changes before joint
        admission.
        """
        if self.closed:
            raise ValueError("physical exchange refused: exchange is closed")
        error, workspace, width = None, None, None
        try:
            width, count = _component_count(components), len(self.vertex_ids)
            arrays = (first, second)
            if any(not _valid_physical_storage(array, width, count) for array in arrays):
                raise ValueError(
                    "paired storage must be writable contiguous component-major float64"
                )
            if np.may_share_memory(*arrays):
                raise ValueError("paired physical fields must have independent storage")
            views = tuple(array.reshape(width, count) for array in arrays)
            if any(not _finite_owned(view, self.owned_mask) for view in views):
                raise ValueError("nonfinite authoritative physical-field input")
            if self.comm is not None:
                workspace = self._workspace(2 * width)
                for rows, buffer in workspace.forward_sends:
                    np.take(views[0], rows, axis=1, out=buffer[:width], mode="clip")
                    np.take(views[1], rows, axis=1, out=buffer[width:], mode="clip")
        except (TypeError, ValueError, MemoryError, OverflowError) as exc:
            error = str(exc) or type(exc).__name__
        # Exactly two equal-width fields participate on every rank. Their
        # common component count therefore also fixes the complete wire
        # schema.
        self._agree(error, width)
        if workspace is not None:
            self._exchange_payload(workspace.requests, workspace.forward_posts, 4301)
            for rows, buffer in workspace.forward_receives:
                views[0][:, rows] = buffer[:width]
                views[1][:, rows] = buffer[width:]
        return first, second

    def sum(
        self, values: npt.NDArray[np.float64], *, components: int = 3, forward: bool = False
    ) -> npt.NDArray[np.float64]:
        """Sum local cell/pair partials to physical owners, zeroing ghosts.

        Inputs must still be local partials. Summing an already published
        field would count shared copies repeatedly. Every rank supplies the
        same ``forward`` flag. ``forward=True`` publishes the sum to all
        ghost copies.
        """
        view, workspace = self._prepare(values, components)
        if workspace is not None:
            self._exchange_payload(workspace.requests, workspace.sum_posts, 4302)
            # Keep caller storage unchanged until every owner has an
            # admissible sum. Stage only shared owner rows, in the original
            # peer order.
            with ds.collective_phase(self.comm, "physical owner sum"):
                staged = workspace.sum_storage[: workspace.width]
                np.take(view, self._sum_rows, axis=1, out=staged, mode="clip")
                with np.errstate(over="ignore", invalid="ignore"):
                    for positions, (_, buffer) in zip(
                        self._peer_sum_positions, workspace.sum_receives
                    ):
                        staged[:, positions] += buffer
                if not np.isfinite(staged).all():
                    raise ValueError("nonfinite assembled physical-field sum")
                if forward:
                    for positions, (_, buffer) in zip(
                        self._peer_sum_positions, workspace.forward_sends
                    ):
                        np.take(staged, positions, axis=1, out=buffer, mode="clip")
            view[:, self._sum_rows] = staged
            if forward:
                self._insert(view, workspace)
            else:
                for rows, _ in workspace.sum_sends:
                    view[:, rows] = 0.0
        return values

    def close(self) -> None:
        if not self.closed:
            if self.comm is not None:
                self.comm.Free()
            self._workspace_cache = None
            self.closed = True


class NodalField(ArrayField):
    """Own a physical nodal field and scalar DOLFINx mirrors per cell type.

    Components occupy contiguous blocks in ``vec``. The coefficient mirrors
    reflect that field after ``push_functions`` or a successful
    interpolation.
    """

    __slots__ = ("components", "functions", "mesh")
    vec: PhysicalVector

    def __init__(self, mesh: GmshMesh, *, components: int | Integral = 3, name: str = "") -> None:
        from dolfinx import fem

        if isinstance(components, bool) or not isinstance(components, Integral) or components < 1:
            raise ValueError("nodal field needs a positive component count")
        super().__init__(np.zeros(int(components) * len(mesh.vertex_ids)), name)
        self.mesh: GmshMesh
        self.components: int
        self.mesh, self.components = mesh, int(components)
        from imppy.mpi.parallel import PhysicalVector

        self.vec = PhysicalVector(self.vec.NumPy(), mesh, components=self.components)
        self.functions: dict[str, tuple[Function, ...]] = {
            kind: tuple(
                fem.Function(piece.space, name=f"{name}_{i}") for i in range(self.components)
            )
            for kind, piece in mesh.submeshes.items()
        }

    @property
    def values(self) -> npt.NDArray[np.float64]:
        """Return a writable (components, local physical vertices) view."""
        return self.vec.NumPy().reshape(self.components, len(self.mesh.vertex_ids))

    def push_functions(self, *, publish: bool = True) -> None:
        """Copy the physical values to the per-type DOLFINx coefficients.

        The default collectively publishes owner values to ghosts first.
        ``publish=False`` copies locally; use it when the physical copies
        have already been updated on every rank.
        """
        if publish:
            self.mesh.forward(self.vec.NumPy(), components=self.components)
        for kind, functions in self.functions.items():
            rows = self.mesh.submeshes[kind].dof_to_physical
            for component, function in enumerate(functions):
                function.x.array[:] = self.values[component, rows]

    def _interpolation_expressions(
        self,
        expressions: _InterpolationInput,
        fem: ModuleType,
    ) -> dict[str, tuple[Constant | Function | Expr, ...]]:
        """Normalize scalar components, giving constants a mesh domain."""
        import ufl

        prepared_expressions = {}
        if set(expressions) != set(self.mesh.submeshes):
            raise ValueError("interpolation needs one expression for each cell type")
        for kind, source in expressions.items():
            scalars: tuple[_Expression, ...]
            if isinstance(source, (tuple, list)):
                scalars = tuple(source)
            elif not isinstance(source, (int, float)) and getattr(source, "ufl_shape", ()) == (
                self.components,
            ):
                scalars = tuple(source[i] for i in range(self.components))
            else:
                scalars = (source,)
            if len(scalars) != self.components:
                raise ValueError("interpolation component count differs")
            converted = []
            for value in scalars:
                expression = ufl.as_ufl(value)
                if expression.ufl_shape != ():
                    raise ValueError("each interpolated component must be scalar")
                if not ufl.domain.extract_domains(expression):
                    # Literal constants need the target mesh's communicator
                    # for DOLFINy's Expression fallback.
                    constant = float(expression)
                    if not np.isfinite(constant):
                        raise ValueError("interpolation constant must be finite")
                    expression = fem.Constant(self.mesh.submeshes[kind].mesh, np.float64(constant))
                converted.append(expression)
            prepared_expressions[kind] = tuple(converted)
        return prepared_expressions

    def _interpolation_candidate(
        self,
        prepared_expressions: dict[str, tuple[Constant | Function | Expr, ...]],
        interpolate: Callable[..., Any],
        fem: ModuleType,
    ) -> tuple[npt.NDArray[np.float64], str | None]:
        """Evaluate private tables and check cell-type traces."""
        candidate = np.empty_like(self.values)
        seen = np.zeros(len(self.mesh.vertex_ids), dtype=bool)
        error = None
        for kind, piece in self.mesh.submeshes.items():
            rows = piece.dof_to_physical
            scratch = fem.Function(piece.space)
            values = np.empty((self.components, len(scratch.x.array)), dtype=scratch.x.array.dtype)
            for component, expression in enumerate(prepared_expressions[kind]):
                # This destination is never a donor. Clear it between
                # components to retain fresh-Function semantics, including
                # unwritten entries.
                if component:
                    scratch.x.array.fill(0.0)
                interpolate(expression, scratch)
                # The DOLFINy linear-combination fast path does not
                # scatter.
                scratch.x.scatter_forward()
                values[component] = scratch.x.array
            if not np.all(np.isfinite(values)):
                error = "interpolation produced nonfinite nodal values"
            if np.any(seen[rows]) and not np.array_equal(
                candidate[:, rows[seen[rows]]], values[:, seen[rows]]
            ):
                error = "cell-type expressions have incompatible shared nodal traces"
            candidate[:, rows] = values
            seen[rows] = True
        if not np.all(seen):
            error = "interpolation did not cover the physical nodal field"
        return candidate, error

    def interpolate(
        self,
        expressions: _InterpolationInput,
    ) -> NodalField:
        """Interpolate UFL expressions into physical nodes, collectively.

        ``expressions`` maps each cell type to a scalar expression, a
        vector expression, or a tuple of scalar component expressions.
        Shared traces must give the same nodal value. Incompatible traces
        are refused before changing the physical field; they are not
        silently averaged into CG1. Private destinations avoid donor/target
        aliasing. PETSc-enabled builds use DOLFINy; PETSc-free builds use
        DOLFINx directly. All ranks of the mesh communicator call in the
        same order, including ranks whose local mesh is empty.
        """
        import dolfinx
        from dolfinx import fem

        if dolfinx.has_petsc:
            from dolfiny.interpolation import interpolate
        else:

            def interpolate_component(expression: Expr | Function, target: Function) -> None:
                # DOLFINy's expression route uses these same DOLFINx APIs.
                # Its package also imports PETSc solvers, which are absent
                # from a PETSc-free DOLFINx installation.
                if isinstance(expression, fem.Function):
                    target.interpolate(expression)
                else:
                    target.interpolate(
                        fem.Expression(
                            expression, target.function_space.element.interpolation_points
                        )
                    )

            interpolate = interpolate_component

        error = None
        try:
            prepared_expressions = self._interpolation_expressions(expressions, fem)
        except (TypeError, ValueError) as exc:
            error = str(exc)
        self.mesh.exchange._agree(error)
        candidate, error = self._interpolation_candidate(prepared_expressions, interpolate, fem)
        self.mesh.exchange._agree(error)
        published = candidate.copy()
        self.mesh.forward(published, components=self.components)
        self.mesh.exchange._agree(
            None
            if np.array_equal(candidate, published)
            else "rank-local expressions have incompatible shared nodal traces"
        )
        self.values[:] = published
        self.push_functions(publish=False)
        return self

    def from_submesh_partials(
        self, partials: dict[str, npt.NDArray[np.float64]], *, forward: bool = False
    ) -> NodalField:
        """Assemble *unreduced* cell partials into the physical field.

        ``partials[kind]`` has shape ``(components, local scalar DOFs)``.
        The caller must not first reverse-scatter those submesh vectors.
        This fold and the physical reverse SUM count every owned element
        exactly once. All ranks participate. With forward=False, ghost
        entries end at zero; forward=True publishes the assembled owner
        values to ghost copies.
        """
        prepared = np.zeros_like(self.values)
        error = None
        try:
            if set(partials) != set(self.mesh.submeshes):
                raise ValueError("one partial table is required for each cell-type submesh")
            for kind, piece in self.mesh.submeshes.items():
                values = np.asarray(partials[kind])
                if (
                    values.dtype != np.float64
                    or values.shape != (self.components, len(piece.dof_to_physical))
                    or not np.all(np.isfinite(values))
                ):
                    raise ValueError("invalid submesh partial shape, dtype or finite values")
                for component in range(self.components):
                    np.add.at(prepared[component], piece.dof_to_physical, values[component])
        except (TypeError, ValueError) as exc:
            error = str(exc)
        self.mesh.exchange._agree(error)
        self.values[:] = prepared
        self.mesh.sum(self.vec.NumPy(), components=self.components, forward=forward)
        return self
