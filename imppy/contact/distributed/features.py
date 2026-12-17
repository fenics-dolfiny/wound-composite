"""Pack reference feature halos for the native contact owner."""

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from imppy.contact.distributed.solver import ContactPartition


def feature_inputs(part: "ContactPartition") -> dict[str, list[tuple[Any, ...]] | npt.NDArray[Any]]:
    """Pack the halo in owner order, or omit its fields if absent."""
    halo = part.features
    if halo is None:
        return {}
    nodes = np.asarray(sorted({v for row in halo.loops for v in row}), dtype=np.int64)
    local = {int(g): i for i, g in enumerate(nodes)}
    return dict(
        feature_nodes=nodes,
        feature_hosts=np.asarray([halo.metadata[int(g)][0] for g in nodes], dtype=np.int64),
        feature_reference=np.asarray(
            [halo.metadata[int(g)][1] for g in nodes], dtype=np.float64
        ).reshape(-1, 3),
        feature_loops=[tuple(local[v] for v in row) for row in halo.loops],
        # Owner element IDs correspond to feature_loops and compare across
        # halo faces.
        feature_owner_of=np.asarray(halo.owner_of, dtype=np.int64),
        feature_faces=np.asarray(halo.face_numbers, dtype=np.int64),
        feature_face_hosts=np.asarray(halo.face_hosts, dtype=np.int64),
    )
