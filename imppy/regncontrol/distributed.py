"""Shared-node assembly and coloured constraint sweeps on the native mesh.

Rows and Gauss-point state stay with their volume owner. Colours separate
elements sharing a vertex, so concurrent row updates cannot race. Ordinary
sweeps exchange only nodal increments. A bounded rare coarse recovery may
gather sparse constraints to one coordinator and return owned multipliers.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, Self

import numpy as np
import numpy.typing as npt

from imppy.fem.fields import as_array
from imppy.mpi import distributed as ds

if TYPE_CHECKING:
    from contextlib import AbstractContextManager
    from typing import Literal, overload

    from mpi4py.MPI import Intracomm

    from imppy.mpi.distributed import _Reduced
    from imppy.mpi.parallel import PhysicalVector
    from imppy.regncontrol.kernels import PreparedImpulse, RegnControlKernels


if TYPE_CHECKING:

    @overload
    def impulse_phase(
        parallel: DistributedRegnControl | None, label: str, *, max_count: Literal[1, 2, 3, 4, 5]
    ) -> AbstractContextManager[npt.NDArray[np.float64]]: ...

    @overload
    def impulse_phase(
        parallel: DistributedRegnControl | None, label: str, *, max_count: int = 0
    ) -> AbstractContextManager[npt.NDArray[np.float64] | None]: ...


def impulse_phase(
    parallel: DistributedRegnControl | None, label: str, *, max_count: int = 0
) -> AbstractContextManager[npt.NDArray[np.float64] | None]:
    """Agree errors and maxima, keeping scratch local in serial."""
    if parallel is None:
        return nullcontext(np.zeros(max_count))
    return ds.collective_phase(parallel.comm, label, max_count=max_count)


class DistributedRegnControl:
    """Shared-node communication for regularization on a fixed partition.

    Construction and numerical collectives include every communicator rank,
    including ranks without cells. Constraint rows stay with their cell
    owner; nodal reductions count physical owners once. fork creates local
    private scratch without a new collective or another configuration
    surface.
    """

    _mixed_plans: dict[tuple[int, int], ds.MixedReduction]

    def __init__(
        self,
        comm: Intracomm,
        vector: PhysicalVector,
        owned: npt.NDArray[np.bool_],
        colours: npt.NDArray[np.int64],
        *,
        coarse_identity: tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], int] | None = None,
    ) -> None:
        self.comm = comm
        self.owned = np.asarray(owned, dtype=bool)
        self.colours = np.asarray(colours, dtype=np.int64)
        self.scratch = vector.CreateVector()
        # The vector allocation belongs to this communication owner and
        # never changes. Keep one view locally: every colour/sweep
        # otherwise rebuilds a Python buffer view, including on an empty
        # rank.
        self._scratch_array = as_array(self.scratch)
        self.n_vertices = len(owned) // 3
        self.n_colours = int(ds.reduce_max(comm, self.colours.max(initial=-1))) + 1
        if coarse_identity is not None:
            # Setup-owned mesh maps already identify every shared vertex.
            # No numbering collective or per-step global coordinate cloud.
            self.coarse_identity = coarse_identity

    def fork(self) -> Self:
        """Private communication scratch over this fixed mesh/owner layout.

        No collective is needed: the original constructor already admitted
        the shared layout. The vector and its cached view belong together;
        a private proposal must not write its authoritative owner's
        storage.
        """
        private = object.__new__(type(self))
        private.comm = self.comm
        private.owned = self.owned
        private.colours = self.colours
        private.n_vertices = self.n_vertices
        private.n_colours = self.n_colours
        if hasattr(self, "coarse_identity"):
            private.coarse_identity = self.coarse_identity
        private.scratch = self.scratch.CreateVector()
        private._scratch_array = as_array(private.scratch)
        private._mixed_plans = {}
        return private

    def sum(self, value: _Reduced) -> _Reduced:
        return ds.reduce_sum(self.comm, value)

    def maximum(self, value: _Reduced) -> _Reduced:
        return ds.reduce_max(self.comm, value)

    def minimum(self, value: _Reduced) -> _Reduced:
        return ds.reduce_min(self.comm, value)

    def mixed(
        self, sums: npt.ArrayLike, maxima: npt.ArrayLike
    ) -> tuple[npt.NDArray[np.float64], ...]:
        """Reduce SUM and MAX lanes with a cached plan per pair of widths.

        Distributed paired lanes share one native SUM/MAX Allreduce.
        Results are detached from the plan's work arrays.
        """
        sums = np.asarray(sums, dtype=float).ravel()
        maxima = np.asarray(maxima, dtype=float).ravel()
        key = (int(sums.size), int(maxima.size))
        plans = self.__dict__.setdefault("_mixed_plans", {})
        plan = plans.get(key)
        if plan is None:
            with ds.collective_phase(self.comm, "mixed reduction plan initialization"):
                plan = ds.MixedReduction(self.comm, key[0], key[1])
            plans[key] = plan
        plan.sums[:] = sums
        plan.maxima[:] = maxima
        s, m = ds.reduce_mixed(plan)
        return np.array(s, dtype=float), np.array(m, dtype=float)

    def agree(self, flag: bool) -> bool:
        return bool(self.maximum(int(bool(flag))))

    def assemble_nodes(self, partials: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Sum scalar element contributions on shared vertices, once."""
        a = self._scratch_array
        a[:] = 0.0
        a[: self.n_vertices] = partials
        ds.cumulate_partials(self.scratch)
        return a[: self.n_vertices].copy()

    def assemble_node_pair(
        self, first: npt.NDArray[np.float64], second: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], ...]:
        """Assemble two scalar vertex fields in ONE cumulate."""
        a = self._scratch_array
        n = self.n_vertices
        a[:] = 0.0
        a[:n] = first
        a[n : 2 * n] = second
        ds.cumulate_partials(self.scratch)
        return a[:n].copy(), a[n : 2 * n].copy()

    def assemble_vector(self, partials: npt.NDArray[np.float64]) -> None:
        """Sum component-major element forces on their shared support."""
        self._scratch_array[:] = partials
        ds.cumulate_partials(self.scratch)
        partials[:] = self._scratch_array

    def groups(self, row_elements: npt.ArrayLike) -> list[npt.NDArray[np.int64]]:
        colours = self.colours[np.asarray(row_elements, dtype=np.int64)]
        active = np.zeros(self.n_colours)
        active[colours] = 1
        active = self.maximum(active)
        return [np.flatnonzero(colours == c) for c in np.flatnonzero(active)]

    def finish_colour(
        self, velocity: npt.NDArray[np.float64], before: npt.NDArray[np.float64]
    ) -> None:
        """Publish this colour's disjoint increments to shared copies."""
        np.subtract(velocity, before, out=self._scratch_array)
        ds.cumulate_partials(self.scratch)
        np.add(before, self._scratch_array, out=velocity)

    def patch_owners(self, row_count: int) -> npt.NDArray[np.int64]:
        """Prepare the owner order once per fixed row set, collectively."""
        active = np.zeros(self.comm.size, dtype=np.int64)
        active[self.comm.rank] = int(row_count > 1)
        return np.flatnonzero(self.maximum(active))

    def patch_sweep(
        self,
        packed: tuple[
            npt.NDArray[np.int64],
            npt.NDArray[np.int64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
        ],
        velocity: npt.NDArray[np.float64],
        inverse_mass: npt.NDArray[np.float64],
        lam: npt.NDArray[np.float64],
        kernels: RegnControlKernels,
        *,
        workspace: PreparedImpulse | None = None,
        owners: npt.NDArray[np.int64] | None = None,
        before: npt.NDArray[np.float64] | None = None,
    ) -> None:
        """Rare fallback across local element colours, serialized by owner.

        Local rows/multipliers never migrate. A worker's block update sees
        complete shared velocities, and its increment is published before
        the next worker starts. This is not a scalable steady-step
        schedule: it runs only for an impulse solve still unconverged after
        half its local sweep budget, with either stretch-only or whole-cell
        rows.
        """
        # Optional cached inputs have uniform presence on all ranks. They
        # are scoped to one active-set pass, never reused across changed
        # row sets.
        if owners is None:
            owners = self.patch_owners(len(lam))
        if before is None:
            before = np.empty_like(velocity)
        for owner in owners:
            with ds.collective_phase(self.comm, "DC coupled worker patch"):
                np.copyto(before, velocity)
                if self.comm.rank == owner:
                    if workspace is not None:
                        workspace.patch(velocity, lam)
                    else:
                        kernels.impulse_patch_sweep(packed, velocity, inverse_mass, lam)
            self.finish_colour(velocity, before)

    def owned_dot(self, a: npt.ArrayLike, b: npt.ArrayLike) -> float:
        return float(self.sum(np.dot(np.asarray(a)[self.owned], np.asarray(b)[self.owned])))


def element_colours(elements: list[tuple[int, ...]], n_vertices: int) -> np.ndarray:
    """Return a setup-only greedy colouring in canonical element order."""
    used: list[set[int]] = [set() for _ in range(n_vertices)]
    colours = np.empty(len(elements), dtype=np.int64)
    for i, vertices in enumerate(elements):
        forbidden = set().union(*(used[v] for v in vertices))
        colour = 0
        while colour in forbidden:
            colour += 1
        colours[i] = colour
        for v in vertices:
            used[v].add(colour)
    return colours
