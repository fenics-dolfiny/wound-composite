"""Activity changes from material failure and numerical mesh distortion.

delete_failed_elements removes selected elements and books their remaining
recoverable energy. Its caller owns mass relumping, removed kinetic energy,
surface rebuilding and transaction commit/rollback.

Element energy and volume services are supplied by the owning runtimes.
This module does not select a material law or perform FEM assembly.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.fem.fields import as_array
from imppy.mpi.distributed import opaque_collective

if TYPE_CHECKING:
    from typing import Protocol

    from mpi4py.MPI import Intracomm

    from imppy.constitutive.energy import EnergyTransfers
    from imppy.fem.cells import CellActivity
    from imppy.fem.fields import ArrayVector, NumpyVec

    class _ActivityField(Protocol):
        @property
        def vec(self) -> ArrayVector | NumpyVec: ...

    class _NodalMirror(_ActivityField, Protocol):
        def Set(self, coefficient: object, /) -> None: ...


@dataclass(frozen=True, slots=True)
class ActiveCells:
    """Direct-caller adapter for element activity and optional mirrors.

    The production FEniCSx owner is fem.cells.CellActivity. This adapter
    retains its caller-supplied cell/cf/h1 field protocol.

    cell supplies a writable element-field vector. cf is the caller's
    integrand coefficient; h1, when present, is its nodal boundary mirror
    and must be synchronized after activity changes.
    For immutable activity, cf is the constant 1 and h1 is absent.

    Without a distributed contact engine the mirror retains the activity
    projection. Under that engine only its sign is read; after a relump the
    indicator of positive physical nodal mass supplies the same support.

    The frozen record preserves bindings, not the mutability of FEM
    storage.
    """

    cell: _ActivityField  # L2 element-wise activity, 1.0 = fully active
    cf: object  # what the integrands multiply by; CONSTANT 1.0 if immutable
    h1: _NodalMirror | None = None

    @property
    def array(self) -> npt.NDArray[np.float64]:
        """Return a fresh writable view of the activity field."""
        return as_array(self.cell.vec)

    def sync_h1(self, comm: Intracomm | None = None, mask: npt.ArrayLike | None = None) -> None:
        """Project activity, or copy a physical-support mask.

        The mask path is local: the relump has already summed physical mass
        and published its owner values. Other callers retain the
        projection. Immutable activity has no nodal mirror.
        """
        if self.h1 is None:
            return
        if mask is not None:
            values = np.asarray(mask)
            target = as_array(self.h1.vec)
            if values.dtype != np.bool_ or values.shape != target.shape:
                raise ValueError("physical support mask must be bool with the nodal mirror shape")
            target[:] = values
            return
        try:
            # The supplied field's Set may communicate. A one-rank failure
            # cannot be repaired by an agreement after that opaque
            # operation.
            with opaque_collective(comm, "cell-active H1 projection"):
                self.h1.Set(self.cf)
        except Exception as exc:
            raise RuntimeError("cell-active H1 projection failed") from exc


def elements_with_points(
    point_mask: npt.NDArray[np.bool_],
    gp2el: npt.NDArray[np.float64] | npt.NDArray[np.bool_] | npt.NDArray[np.uint64],
    n_el: int,
) -> npt.NDArray[np.bool_]:
    """Return the elements that own at least one flagged point.

    Pure.
    """
    pm = np.asarray(point_mask, dtype=bool)
    indices = np.asarray(gp2el)
    if pm.ndim != 1 or indices.ndim != 1 or indices.shape != pm.shape:
        raise ValueError("point_mask and gp2el: one 1-d shape")
    if indices.dtype.kind not in ("i", "u"):
        raise IndexError("gp2el: expected an integer index array")
    if indices.dtype.kind == "u" and np.any(indices > np.uint64(np.iinfo(np.dtype("l")).max)):
        raise IndexError("gp2el: index exceeds long range")
    count = int(n_el)
    if count < 0:
        raise ValueError("n_el must be non-negative")
    selected = indices[pm]
    if np.any(selected < 0) or np.any(selected >= count):
        raise IndexError("gp2el out of range")
    el = np.zeros(count, dtype=bool)
    if pm.any():
        el[selected] = True
    return el


def delete_failed_elements(
    *,
    cells: CellActivity,
    failed_elements: npt.ArrayLike,
    energy_transfers: EnergyTransfers,
    se_of_elements: Callable[..., Any],
    tag: str = "damage_dissip Deletion",
    reason: str = "meeting the configured removal criterion",
    report: Callable[..., Any] = print,
    work: float = 0.0,
) -> tuple[bool, int]:
    """Remove the caller's selected elements at the ACCEPTED state.

    The caller supplies a Boolean mask in owned-cell order; this helper
    does not choose a damage fraction or geometric criterion. Selected
    cells with positive activity are deactivated. Their recoverable energy,
    evaluated by se_of_elements with their current activity weights, plus
    the signed last-interval correction work is added once to
    removed_internal.

    Return (changed, count). The activity and energy account are mutated
    here; the caller owns mass relumping, removed kinetic energy, contact
    rebuilding and rollback of the complete removal transaction.
    """
    arr_act = cells.array
    fe = np.asarray(failed_elements)
    if fe.shape != arr_act.shape or fe.dtype != np.bool_:
        raise ValueError(
            f"deletion: failed_elements must be a bool array of shape {arr_act.shape}, "
            f"got {fe.dtype} of shape {fe.shape}"
        )
    # Every positive activity denotes an existing cell.
    mask_del = fe & (arr_act > 0.0)
    if not np.any(mask_del):
        return False, 0
    # Book the recoverable energy still carried by the selected cells.
    dE_int = se_of_elements(mask_del, elem_weight=np.where(mask_del, arr_act, 0.0))
    if not np.isfinite(dE_int) or dE_int < 0.0:
        raise FloatingPointError(f"deletion: the removed recoverable energy is {dE_int!r}")
    if not np.isfinite(work):
        raise FloatingPointError(f"deletion: the removed cells' last-interval work is {work!r}")
    updated = energy_transfers.removed_internal + float(dE_int) + float(work)
    if not np.isfinite(updated):
        raise FloatingPointError("deletion: nonfinite accumulated removed recoverable energy")
    energy_transfers.removed_internal = updated
    arr_act[mask_del] = 0.0
    n_del = int(np.count_nonzero(mask_del))
    # `report` is the caller's channel: inside the driver's deletion
    # transaction the line is staged and published only once the commit
    # succeeded
    report(f"[{tag}] Deleted {n_del} element(s) {reason} (removed energy {dE_int + work:.3e} J).")
    return True, n_del


def element_average_J(
    arr_act: npt.NDArray[np.float64], v_arr: npt.NDArray[np.float64], j_arr: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return det(F) means, with benign placeholders on deleted cells.

    Every existing cell requires a finite positive REFERENCE volume and a
    finite integral. Neither existence nor division uses a dimensional
    cutoff: a valid small cell has the same mean as a geometrically scaled
    copy. Negative finite means remain collapse evidence.
    """
    activity, volumes, integrals = (np.asarray(a, dtype=float) for a in (arr_act, v_arr, j_arr))
    if activity.ndim != 1 or volumes.shape != activity.shape or integrals.shape != activity.shape:
        raise ValueError("element-average J requires equally sized one-dimensional arrays")
    if not np.all(np.isfinite(activity)):
        raise FloatingPointError("element-average J requires finite activity")
    live = activity > 0.0
    if (
        np.any(~np.isfinite(volumes[live]))
        or np.any(volumes[live] <= 0.0)
        or np.any(~np.isfinite(integrals[live]))
    ):
        raise FloatingPointError(
            "existing element requires positive finite reference volume and finite det(F) integral"
        )
    means = np.ones(activity.shape, dtype=float)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        np.divide(integrals, volumes, out=means, where=live)
    if not np.all(np.isfinite(means[live])):
        raise FloatingPointError("existing element-average det(F) is nonfinite")
    return means


def element_J_min_parts(
    arr_act: npt.ArrayLike, v_arr: npt.ArrayLike, j_arr: npt.ArrayLike
) -> tuple[float, int]:
    """Local (minimum, count) of element means for cells with activity > 0.

    Empty selection returns (+inf, 0). Nonfinite activity or invalid
    live-cell data returns (-inf, count) so the failure survives MPI MIN.
    """
    arr_act = np.asarray(arr_act, dtype=float)
    v_arr = np.asarray(v_arr, dtype=float)
    j_arr = np.asarray(j_arr, dtype=float)
    mask = arr_act > 0.0
    n = int(np.count_nonzero(mask))
    try:
        means = element_average_J(arr_act, v_arr, j_arr)
    except FloatingPointError:
        # Carry worker failure through the owner's existing MIN collective.
        # Raising here would strand peers before they enter that reduction.
        return float("-inf"), n
    if n == 0:
        return float("inf"), 0
    return float(np.min(means[mask])), n


def min_element_average_J(
    arr_act: npt.ArrayLike, v_arr: npt.ArrayLike, j_arr: npt.ArrayLike
) -> float:
    """Return the finite minimum of the existing-cell det(F) means.

    v_arr holds reference volumes; j_arr holds reference-weighted point
    integrals, without an activity multiplier. Activity > 0 selects cells.
    Finite negative means are returned for the caller's threshold check.
    Empty selection or invalid existing-cell data raises. This helper
    performs no MPI reduction; distributed callers use element_J_min_parts
    instead.
    """
    m, n = element_J_min_parts(arr_act, v_arr, j_arr)
    if n == 0 and m == np.inf:
        raise RuntimeError("no existing positive-volume element remains")
    if not np.isfinite(m):
        raise FloatingPointError("invalid existing element-average det(F) evidence")
    return m
