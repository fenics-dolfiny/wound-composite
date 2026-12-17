"""Body-family selections for numerical controls, independent of validity.

Target regions have label zero; projectile regions have nonzero labels.
These are body labels, not material-card IDs. Distortion control excludes
rigid projectiles. Selection never modifies physical material activity.
"""

from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from imppy.config import Config
    from imppy.fem.cells import CellActivity
    from imppy.regncontrol.distortion_control import DistortionReferenceTables

    _BodySelection = tuple[str, bool, npt.NDArray[np.bool_], npt.NDArray[np.bool_]]


def body_mask(labels: npt.ArrayLike, selection: str) -> npt.NDArray[np.bool_]:
    """Select target, projectile or both families in the label array."""
    labels = np.asarray(labels)
    if selection == "both":
        return np.ones(labels.shape, dtype=bool)
    if selection == "plate":
        return np.asarray(labels == 0, dtype=bool)
    if selection == "bullet":
        return np.asarray(labels != 0, dtype=bool)
    raise ValueError("body selection must be both, plate or bullet")


def dc_body_mask(cfg: "Config", labels: npt.ArrayLike | None) -> npt.NDArray[np.bool_] | None:
    """None selects both deformable bodies without allocating a mask."""
    selection = getattr(cfg.distortion, "dc_bodies", "both")
    rigid = getattr(getattr(cfg, "scenario", None), "rigid_bullet", False)
    if selection == "both" and not rigid:
        return None
    if labels is None:
        raise ValueError("selected distortion control requires material body labels")
    mask = body_mask(labels, selection)
    if rigid:
        mask &= np.asarray(labels) == 0
    return mask


def _point_parents(gp2el: npt.ArrayLike, cell_count: int) -> npt.NDArray[np.intp]:
    """Validate local cell indices for mask gathers and scatters."""
    parents = np.asarray(gp2el)
    if (
        parents.ndim != 1
        or parents.dtype.kind not in "iu"
        or np.any(parents < 0)
        or np.any(parents >= cell_count)
    ):
        raise ValueError("distortion control requires valid point-to-cell indices")
    return np.asarray(parents, dtype=np.intp)


def dc_selection(
    cfg: "Config", element_labels: npt.NDArray[np.int32], gp2el: npt.ArrayLike
) -> "_BodySelection | None":
    """Cache body/rigid settings and read-only element/point masks."""
    mask = dc_body_mask(cfg, element_labels)
    if mask is None:
        return None
    mask.setflags(write=False)
    gp_mask = mask[_point_parents(gp2el, len(mask))]
    gp_mask.setflags(write=False)
    return (
        getattr(cfg.distortion, "dc_bodies", "both"),
        getattr(getattr(cfg, "scenario", None), "rigid_bullet", False),
        mask,
        gp_mask,
    )


def dc_masks(
    cfg: "Config", tables: "DistortionReferenceTables", point_labels: npt.NDArray[np.int32]
) -> tuple[npt.NDArray[np.bool_] | None, npt.NDArray[np.bool_] | None]:
    """Return element/point masks; reuse setup masks if settings match."""
    cached: _BodySelection | None = getattr(tables, "body_selection", None)
    key = (
        getattr(cfg.distortion, "dc_bodies", "both"),
        getattr(getattr(cfg, "scenario", None), "rigid_bullet", False),
    )
    if cached is not None and cached[:2] == key:
        return cached[2:]
    labels = tables.cell_body_labels
    if labels is not None:
        elements = dc_body_mask(cfg, labels)
        if elements is None:
            return None, None
        return elements, elements[_point_parents(tables.gp2el, len(elements))]

    points = dc_body_mask(cfg, point_labels)
    if points is None:
        return None, None
    parents = _point_parents(tables.gp2el, len(tables.nvert))
    if points.shape != parents.shape:
        raise ValueError("distortion body labels must match the point-to-cell map")
    elements = np.zeros(len(tables.nvert), dtype=bool)
    np.logical_or.at(elements, parents, points)
    return elements, points


def selected_activity(
    cells: "CellActivity", mask: npt.NDArray[np.bool_] | None
) -> "CellActivity | SimpleNamespace":
    """Expose selected cells to control; material activity is unchanged."""
    if mask is None:
        return cells
    activity = np.asarray(cells.array)
    if activity.shape != np.shape(mask):
        raise ValueError("distortion body mask must match element activity")
    return SimpleNamespace(array=np.where(mask, activity, 0.0))
