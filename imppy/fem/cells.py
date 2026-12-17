"""Live element activity and interpolation on serial and MPI layouts."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import repeat
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.fem.fields import ArrayField
from imppy.fem.operators import _activity
from imppy.mpi.distributed import collective_phase

if TYPE_CHECKING:
    from mpi4py.MPI import Intracomm

    from imppy.config import Config
    from imppy.fem.operators import Geometry
    from imppy.geometry.mesh import GmshMesh


def _vertex_partials(
    geometry: Geometry,
    cell_values: npt.NDArray[np.float64] | None = None,
    *,
    chunk_cells: int = 4096,
) -> npt.NDArray[np.float64]:
    """Scatter local cell-major values to vertices, excluding padding."""
    result = np.zeros(geometry.n_vertices)
    vertices, widths = geometry.elverts, geometry.nvert
    if not (
        isinstance(vertices, np.ndarray)
        and vertices.ndim == 2
        and isinstance(widths, np.ndarray)
        and widths.ndim == 1
        and widths.dtype.kind in "iu"
        and (cell_values is None or (isinstance(cell_values, np.ndarray) and cell_values.ndim == 1))
    ):
        # Preserve per-row slicing for irregular layouts and noninteger
        # widths.
        contributions = repeat(1.0) if cell_values is None else cell_values
        for row, width, value in zip(vertices, widths, contributions):
            np.add.at(result, row[:width], value)
        return result
    count = min(len(vertices), len(widths))
    if cell_values is not None:
        count = min(count, len(cell_values))
    slots = np.arange(vertices.shape[1])
    for begin in range(0, count, chunk_cells):
        end = min(begin + chunk_cells, count)
        nodes = vertices[begin:end]
        extent = widths[begin:end]
        if extent.dtype.kind == "i":
            extent = np.clip(extent.astype(np.intp, copy=False), -len(slots), len(slots))
            extent = np.where(extent < 0, extent + len(slots), extent)
        valid = slots[None, :] < extent[:, None]
        values = (
            1.0
            if cell_values is None
            else np.broadcast_to(cell_values[begin:end, None], nodes.shape)[valid]
        )
        np.add.at(result, nodes[valid], values)
    return result


@dataclass(slots=True)
class CellActivity:
    """Cell existence and optional nodal support on the physical mesh.

    ``array`` has one value per owned cell: positive means existing, zero
    means deleted. It is distinct from point damage and retained inertia.
    ``h1`` exists only when activity can change. Synchronization either
    averages incident cell activity or copies an already assembled
    positive-physical-mass mask; it does not compute numerical inertia.
    """

    cell: ArrayField
    geometry: Geometry | None
    mesh: GmshMesh | None = None
    h1: ArrayField | None = None
    _counts: npt.NDArray[np.float64] | None = None

    @classmethod
    def build(cls, cfg: Config, geometry: Geometry, mesh: GmshMesh | None = None) -> CellActivity:
        result = cls(ArrayField(np.ones(geometry.n_cells), "cell_active"), geometry, mesh)
        if cfg.active_cells_mutable:
            result.h1 = ArrayField(np.ones(geometry.n_vertices), "node_active")
            counts = _vertex_partials(geometry)
            if mesh is not None:
                mesh.sum(counts, components=1, forward=True)
            if np.any(counts <= 0.0) or not np.all(np.isfinite(counts)):
                raise ValueError("every physical activity node needs an incident owned/ghost cell")
            counts.setflags(write=False)
            result._counts = counts
        return result

    @property
    def array(self) -> npt.NDArray[np.float64]:
        return self.cell.vec.NumPy()

    @property
    def cf(self) -> CellActivity:
        return self

    def __array__(
        self, dtype: npt.DTypeLike | None = None, copy: bool | None = None
    ) -> npt.NDArray[Any]:
        """Expose activity with NumPy's dtype and copy-ownership rules."""
        return np.array(self.array, dtype=dtype, copy=copy)

    def sync_h1(self, comm: Intracomm | None = None, mask: npt.ArrayLike | None = None) -> None:
        """Project activity, or copy globally assembled support.

        A mask is validated and written locally inside its caller's agreed
        phase. It is the positive-physical-mass indicator, never retained
        or floor inertia. Callers without an engine keep the fractional
        average.
        """
        if self.h1 is None:
            return
        if mask is not None:
            values = np.asarray(mask)
            target = self.h1.vec.NumPy()
            if values.dtype != np.bool_ or values.shape != target.shape:
                raise ValueError("physical support mask must be bool with the nodal mirror shape")
            target[:] = values
            return
        if comm is None and self.mesh is not None:
            comm = self.mesh.comm
        with collective_phase(comm, "physical activity interpolation"):
            geometry, counts = self.geometry, self._counts
            if geometry is None or counts is None:
                raise ValueError("activity projection requires geometry and incident cell counts")
            target = self.h1.vec.NumPy()
            if target.shape != (geometry.n_vertices,) or counts.shape != target.shape:
                raise ValueError("activity projection requires one count and value per node")
            if not target.flags.writeable:
                raise ValueError("nodal activity must be writable")
            values = _vertex_partials(geometry, _activity(geometry, self.array))
        if self.mesh is not None:
            self.mesh.sum(values, components=1, forward=True)
        np.divide(values, counts, out=values)
        target[:] = values
