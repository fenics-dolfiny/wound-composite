"""Whole-cell trial-end acceptance, independent of contact role and GPs.

Certifies the vertex-defined HEX8/WEDGE6/TET4 map. A positive endpoint
certificate is not a continuous-in-time certificate of the intervening
drift. inspect() changes no physical state, force or activity and performs
no MPI. Selection and validity caches may be refreshed. The driver agrees
failures across ranks before committing material history or interval work.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.fem import validity

if TYPE_CHECKING:
    from imppy.contact.kernels import ContactKernels

_Certificate = tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]
_Witness = tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]


def resolve_cell_unknowns(
    coordinates: npt.NDArray[np.float64],
    reference_coefficients: npt.NDArray[np.float64],
    scale: npt.NDArray[np.float64],
    cell_classification: npt.NDArray[np.int64],
    minima: npt.NDArray[np.float64],
    *,
    max_depth: int,
    min_ratio: float,
    reference_reserve: npt.NDArray[np.float64] | None = None,
    exact_positive: Callable[..., bool] | None = None,
) -> npt.NDArray[np.int64]:
    """Resolve unknown cells by positive-only exact completion.

    The ordinary floating/native certificate remains the fast path. Only
    unresolved rows run the selected exact service; successful completion
    changes their classification alone, without rewriting minima, points or
    geometry.
    """
    unknown = np.flatnonzero(np.asarray(cell_classification) == 0)
    if not len(unknown):
        return cell_classification
    unknown = unknown[np.isfinite(np.asarray(minima)[unknown])]
    if not len(unknown):
        return cell_classification
    if exact_positive is None:
        from imppy.fem._exact_cell import cell_positive
    else:
        cell_positive = exact_positive
    result = np.array(cell_classification, copy=True)
    for j in unknown:
        reserve = None if reference_reserve is None else reference_reserve[j]
        if cell_positive(
            coordinates[j],
            reference_coefficients[j],
            scale[j],
            min_ratio=min_ratio,
            max_depth=max_depth,
            reference_reserve=reserve,
        ):
            result[j] = 1
    return result


@dataclass(frozen=True, slots=True)
class CellCertificateGroup:
    elements: npt.NDArray[np.int64]
    vertices: npt.NDArray[np.int64]
    scale: npt.NDArray[np.float64]
    reference_coefficients: npt.NDArray[np.float64]
    certify: Callable[..., _Certificate]
    witness: Callable[..., _Witness] | None = None
    # None means the caller supplied an exact reference polynomial.
    reference_reserve: npt.NDArray[np.float64] | None = None
    certify_carried: Callable[..., _Certificate] | None = None


def _immutable_array(values: npt.ArrayLike) -> npt.NDArray[Any]:
    """Copy a proof table with no writable base or re-enableable owner."""
    array = np.ascontiguousarray(values)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


class _CellSelection:
    """One group's activity-selected tables for one activity pattern."""

    __slots__ = (
        "coefficients",
        "flat",
        "group",
        "pattern",
        "reference_reserve",
        "scale",
        "take",
        "vertices",
    )

    def __init__(
        self,
        pattern: npt.NDArray[np.bool_],
        take: npt.NDArray[np.int64],
        group: "CellCertificateGroup",
    ) -> None:
        self.group = group
        self.pattern, self.take = _immutable_array(pattern), _immutable_array(take)
        self.vertices = _immutable_array(group.vertices[take])
        self.flat = self.vertices.ravel()
        self.coefficients = _immutable_array(group.reference_coefficients[take])
        self.scale = _immutable_array(group.scale[take])
        self.reference_reserve = (
            None
            if group.reference_reserve is None
            else _immutable_array(group.reference_reserve[take])
        )


@dataclass(frozen=True, slots=True)
class CellAdmissibility:
    """Check existing cells against a reference-map Jacobian margin.

    Only classification 1 accepts a cell. Failure records preserve the key
    'verdict': -1 denotes a sampled threshold violation, 0 an unresolved
    check. A sampled violation alone does not prove a fold or authorize
    removal. Selection and carried-positive caches are local implementation
    state; inspection never commits material, activity or nodal fields.
    """

    reference: np.ndarray
    element_ids: np.ndarray
    groups: tuple[CellCertificateGroup, ...]
    min_ratio: float
    rank: int = 0
    max_depth: int = 6
    selections: dict[int, list[_CellSelection]] = field(default_factory=dict, compare=False)
    # Optional selected service for the same positive-only completion at
    # reference setup and every final trial; None keeps the Python
    # reference.
    exact_positive: Callable[..., bool] | None = field(default=None, compare=False, repr=False)
    # Coordinate-only positive proofs, allocated only by native HEX
    # factories. A record's reference group/depth is its immutable
    # generation. Activity and rollback do not invalidate a geometric
    # statement about coordinates.
    carry_records: (
        "dict[int, tuple[CellCertificateGroup, int, npt.NDArray[np.float64], "
        "npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64], "
        "npt.NDArray[np.float64]]] | None"
    ) = field(default=None, compare=False, repr=False)

    def _select(
        self, index: int, group: "CellCertificateGroup", activity: npt.NDArray[np.float64]
    ) -> "_CellSelection":
        """Return the group's tables for this activity pattern.

        Local arrays only: no collective.
        """
        pattern = activity[group.elements] > 0.0
        entries = self.selections.setdefault(index, [])
        for entry in entries:
            if entry.group is group and np.array_equal(pattern, entry.pattern):
                return entry
        entry = _CellSelection(pattern, np.flatnonzero(pattern), group)
        entries.append(entry)
        del entries[:-3]
        return entry

    def _carry_record(
        self, index: int, group: "CellCertificateGroup"
    ) -> tuple[npt.NDArray[np.float64], ...] | None:
        if self.carry_records is None:
            return None
        record = self.carry_records.get(index)
        if record is not None and record[0] is group and record[1] == self.max_depth:
            return record[2:]
        try:
            n = len(group.elements)
            arrays = (np.zeros((n, 8, 3)), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n))
            self.carry_records[index] = (group, self.max_depth, *arrays)
            return arrays
        except MemoryError:
            # Optional memo storage must not refuse an otherwise admissible
            # cell; the ordinary current-coordinate certificate remains.
            return None

    @classmethod
    def from_connectivity(
        cls,
        reference: npt.NDArray[np.float64],
        cells: list[npt.NDArray[np.int64]] | npt.NDArray[np.int64],
        kernels: "ContactKernels",
        min_ratio: float,
        element_ids: npt.NDArray[np.int64] | None = None,
        rank: int = 0,
        max_depth: int = 6,
        *,
        exact_positive: Callable[..., bool] | None = None,
    ) -> "CellAdmissibility":
        """Build the same certificate from fixed linear corner-node maps.

        Cells must use validity's HEX8/PRISM6/TET4 reference-corner order.
        The importing backend owns the mapping from its finite-element node
        order. No FEM package, curved geometry or moving reference map is
        inferred from a vertex count; this entry explicitly selects those
        three linear isoparametric map families.
        """
        if not np.isfinite(min_ratio) or not 0.0 < min_ratio <= 1.0:
            raise ValueError("invalid cell Jacobian margin")
        if type(max_depth) is not int or not 0 <= max_depth <= 8:
            raise ValueError("cell Jacobian max_depth must be an integer in [0, 8]")
        supplied = np.asarray(reference)
        if supplied.dtype.kind not in "fiu":
            raise ValueError("cell certificate requires real reference coordinates")
        coordinates = np.array(supplied, dtype=np.float64, order="C", copy=True)
        if coordinates.ndim != 2 or coordinates.shape[1] != 3 or not np.isfinite(coordinates).all():
            raise ValueError("cell certificate requires finite reference coordinates (n,3)")
        coordinates.setflags(write=False)
        grouped: dict[int, list[tuple[int, npt.NDArray[np.int64]]]] = {}
        cells = list(cells)
        for index, row in enumerate(cells):
            vertices = np.asarray(row)
            if (
                vertices.ndim != 1
                or vertices.dtype.kind not in "iu"
                or len(vertices) not in (4, 6, 8)
                or np.any(vertices < 0)
                or np.any(vertices >= len(coordinates))
                or len(np.unique(vertices)) != len(vertices)
            ):
                raise ValueError(
                    "cell certificate requires valid distinct HEX8/PRISM6/TET4 vertex indices"
                )
            grouped.setdefault(len(vertices), []).append((index, vertices))
        if element_ids is not None:
            ids = np.asarray(element_ids)
            if (
                ids.shape != (len(cells),)
                or ids.dtype.kind not in "iu"
                or np.any(ids < 0)
                or len(np.unique(ids)) != len(ids)
            ):
                raise ValueError("cell certificate requires unique nonnegative element IDs")
        return cls._from_groups(
            coordinates,
            grouped,
            kernels,
            min_ratio,
            len(cells),
            element_ids,
            rank,
            max_depth,
            exact_positive=exact_positive,
        )

    @classmethod
    def _from_groups(
        cls,
        coordinates: npt.NDArray[np.float64],
        grouped: dict[int, list[tuple[Any, ...]]],
        kernels: "ContactKernels",
        min_ratio: float,
        n_elements: int,
        element_ids: npt.NDArray[np.int64] | None,
        rank: int,
        max_depth: int,
        *,
        exact_positive: Callable[..., bool] | None = None,
    ) -> "CellAdmissibility":
        coordinates = _immutable_array(coordinates)
        groups = []
        for n, rows in sorted(grouped.items()):
            indices = np.array([r[0] for r in rows], dtype=np.int64)
            vertices = np.array([r[1] for r in rows], dtype=np.int64)
            ref_fn = {8: validity.hex_ref, 6: validity.wedge_ref, 4: validity.tet_ref}[n]
            reference_coords = coordinates[vertices]
            scale = ref_fn(reference_coords)
            if not np.all(np.isfinite(scale)) or np.any(scale == 0):
                raise ValueError("cell certificate: singular reference geometry")
            # Cache ORIGINAL-reference coefficient formation uncertainty
            # once. A rounded-positive reference polynomial alone does not
            # prove the original reference map positive. The zero-threshold
            # current proof uses its own coordinate reserve before any
            # ratio is admitted.
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                coefficients, reference_reserve = validity._cell_current_coefficients(
                    reference_coords, scale
                )
            reference_classification, ref_minima = kernels.cell_validity(
                reference_coords,
                coefficients,
                scale,
                max_depth=max_depth,
                min_ratio=0.0,
                reference_reserve=reference_reserve,
            )
            reference_classification = resolve_cell_unknowns(
                reference_coords,
                coefficients,
                scale,
                reference_classification,
                ref_minima,
                max_depth=max_depth,
                min_ratio=0.0,
                reference_reserve=reference_reserve,
                exact_positive=exact_positive,
            )
            if np.any(reference_classification != 1):
                raise ValueError("cell certificate: reference map not certified positive")
            coefficients, reference_reserve = map(
                _immutable_array, (coefficients, reference_reserve)
            )
            indices, vertices, scale = map(_immutable_array, (indices, vertices, scale))
            groups.append(
                CellCertificateGroup(
                    indices,
                    vertices,
                    scale,
                    coefficients,
                    kernels.cell_validity,
                    getattr(kernels, "cell_witness", validity.cell_witness),
                    reference_reserve,
                    getattr(kernels, "cell_validity_carried", None) if n == 8 else None,
                )
            )
        ids = _immutable_array(
            np.arange(n_elements, dtype=np.int64) if element_ids is None else element_ids
        )
        result = cls(
            coordinates,
            ids,
            tuple(groups),
            float(min_ratio),
            rank,
            max_depth,
            exact_positive=exact_positive,
            carry_records={} if any(g.certify_carried is not None for g in groups) else None,
        )
        failure = result.inspect(np.zeros(3 * len(coordinates)), np.ones(n_elements))
        if failure is not None:
            raise ValueError(f"cell certificate: invalid reference cell: {failure}")
        return result

    def inspect(
        self, displacement: npt.NDArray[np.float64], activity: npt.NDArray[np.float64]
    ) -> dict[str, Any] | None:
        """Return the first failing active local cell, or None."""
        failures = self.inspect_all(displacement, activity)
        return failures[0] if failures else None

    def inspect_all(
        self,
        displacement: npt.ArrayLike,
        activity: npt.ArrayLike,
        *,
        min_ratio: float | None = None,
    ) -> list[dict[str, Any]]:
        """Return all failing existing local cells, without communication.

        Activity > 0 includes cells selected for later deletion; only
        commit removes them. Local caches can change. Return evaluation
        exceptions as failure records for the caller's existing
        rank-agreement phase.
        """
        try:
            threshold = self.min_ratio if min_ratio is None else float(min_ratio)
            u = np.asarray(displacement).reshape(3, len(self.reference)).T
            activity = np.asarray(activity)
            if (
                activity.shape != self.element_ids.shape
                or not np.all(np.isfinite(activity))
                or np.any(activity < 0.0)
            ):
                raise ValueError("cell certificate requires finite nonnegative element activity")
            # the current coordinates once for every group: X[v] + u[v] and
            # (X + u)[v] are the same additions, bit for bit; one take per
            # group
            current = self.reference + u
            failures = []
            for index, group in enumerate(self.groups):
                selected = self._select(index, group, activity)
                take = selected.take
                if not len(take):
                    continue
                vertices = selected.vertices
                coords = current.take(selected.flat, axis=0).reshape(len(take), -1, 3)
                options = (
                    {}
                    if selected.reference_reserve is None
                    else {"reference_reserve": selected.reference_reserve}
                )
                carried = group.certify_carried
                if carried is None or (record := self._carry_record(index, group)) is None:
                    cell_classification, minima = group.certify(
                        coords,
                        selected.coefficients,
                        selected.scale,
                        max_depth=self.max_depth,
                        min_ratio=threshold,
                        **options,
                    )
                else:
                    # A reused minimum is only a finite marker of the
                    # proved positive branch. Failure evidence and moving
                    # witnesses always come from a fresh ordinary
                    # evaluation.
                    cell_classification, minima = carried(
                        coords,
                        selected.coefficients,
                        selected.scale,
                        self.max_depth,
                        threshold,
                        selected.reference_reserve,
                        take,
                        *record,
                    )
                cell_classification = resolve_cell_unknowns(
                    coords,
                    selected.coefficients,
                    selected.scale,
                    cell_classification,
                    minima,
                    max_depth=self.max_depth,
                    min_ratio=threshold,
                    exact_positive=self.exact_positive,
                    **options,
                )
                finite = np.all(np.isfinite(coords), axis=(1, 2)) & np.isfinite(minima)
                bad = np.flatnonzero((cell_classification != 1) | ~finite)
                for j in bad:
                    e = int(group.elements[take[j]])
                    failures.append(
                        dict(
                            rank=self.rank,
                            local_element=e,
                            element=int(self.element_ids[e]),
                            verdict=int(cell_classification[j]) if finite[j] else 0,
                            min_sample=float(minima[j]) if finite[j] else None,
                            min_ratio=threshold,
                            max_depth=self.max_depth,
                            outcome="below_threshold"
                            if finite[j] and cell_classification[j] == -1
                            else "unresolved",
                            measure="det(J_current)/det(J_reference) at the same reference point",
                            sample_scope="corners only; not the whole-cell minimum",
                            reference=self.reference[vertices[j]].tolist(),
                            trial_coordinates=coords[j].tolist(),
                        )
                    )
        except Exception as exc:
            return [dict(rank=self.rank, error=f"{type(exc).__name__}: {exc}")]
        return failures
