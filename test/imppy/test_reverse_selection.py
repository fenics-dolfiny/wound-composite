"""Reverse nearest-face certificates in the native contact operator."""

from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from _contact_fixture import contact_parameters
from _mesh_fixture import HEX_FACES, gmsh_hex_vertices

from imppy.contact.state import ContactState


def _overlap(
    native_contact: ModuleType,
    xyz: npt.NDArray[np.float64],
    cells: npt.NDArray[np.int64],
    faces: npt.NDArray[np.int64],
    *,
    membership: bool = False,
    features: bool = True,
    topk: int = 0,
    **options: object,
) -> dict[str, Any]:
    """Measure overlap at the final vertex without applying forces."""
    n = len(xyz)
    nodes = [n - 1]
    empty = np.empty(0, dtype=np.int64)
    nf, width = faces.shape
    nc, arity = cells.shape
    scales = np.full(nc, 0.125 if arity == 8 else 1.0)
    # Each owner supplies the same number of contiguous faces.
    first = np.arange(nc) * (nf // nc)
    owners = np.repeat(np.arange(nc), nf // nc)
    offsets = np.zeros(nf + 1, dtype=np.int64)
    owner = (arity * np.arange(nf + 1), cells[owners].ravel(), owners, first, scales)
    topology = native_contact.ForwardTopology(
        n, width * np.arange(nf + 1), faces.ravel(), offsets, empty, nodes, owner
    )
    bounds = np.zeros((2, 3))
    arrays = dict(
        coordinates=xyz,
        topology=topology,
        activity=[],
        history_mask=[],
        pool_offsets=empty,
        pool_faces=empty,
        owner=dict(bounds=bounds, face_activity=None, has_activity=False, h=1, quad_epsilon=1e-12),
    )
    parameters = dict(
        old_zmin=-np.inf,
        envelope=[-np.inf] * 3 + [np.inf] * 3,
        active_min=0,
        hysteresis=0,
        dip_factor=1,
    )
    search = dict(
        arrays=arrays,
        parameters=parameters,
        slaves=nodes,
        bullet_vertices=np.unique(cells),
        h_min=1,
        hysteresis=0,
        topk=topk,
        filter=(0, 0, 0),
        reset=False,
    )
    if membership:
        assert arity == 8
        search["membership"] = (cells.ravel(), np.full(nc, arity), scales)
    request = dict(
        reverse=True,
        physical=False,
        nodes=[],
        selected={},
        neighbor_offsets=offsets,
        neighbor_indices=empty,
        areas=np.ones(n),
        master_active=0,
        z_threshold=-np.inf,
        bounds_min=bounds[0],
        bounds_max=bounds[1],
        activity=None,
        activity_threshold=0,
        reverse_search=search,
    )
    if features:
        # Rotate the evidence loops so the operator must match vertices
        # by identity.
        loops = np.roll(faces, 1, axis=1)
        support = native_contact.FeatureTopology(loops)
        request.update(
            feature_fields=support.geometry(xyz),
            feature_loops=loops,
            feature_stars=support.stars(np.arange(nf)),
        )
    result: dict[str, Any] = native_contact.contact_step(
        ContactState(kin_planes=[None]),
        [request],
        contact_parameters(**options),
        xyz,
        np.zeros(3 * n),
        np.zeros_like(xyz),
        np.ones(n),
        None,
    )
    return result


def test_buried_face_retry(native_contact: ModuleType) -> None:
    cube = gmsh_hex_vertices()
    cells = np.arange(16).reshape(2, 8)
    faces = cells[:, np.asarray(HEX_FACES)].reshape(-1, 4)
    point = [3 / 16, 0.5, 0.5]
    xyz = np.vstack((cube, cube + np.array([0.25, 0, 0]), point))
    args = (native_contact, xyz, cells, faces)
    # The nearer left wall at x=1/4 is inside the first cube. Membership
    # requires a retry at the exterior wall x=0.
    assert _overlap(*args)["n_opp"] == 0
    pending = _overlap(*args, membership=True)
    assert pending == dict(exposed_requests=[(16, point)], exposed_active=list(range(12)))
    for face, position, bound, error in (
        (5, [0.25, 0.5, 0.5], 0.04, "stale slave"),
        (12, point, 0.04, "inactive face"),
        (5, point, 0.03, "does not enclose"),
        (11, point, 0.04, "admitted interior"),
    ):
        with pytest.raises(ValueError, match=error):
            _overlap(*args, membership=True, exposed_faces=[(16, face, position, bound)])
    result = _overlap(*args, membership=True, exposed_faces=[(16, 5, point, 0.04)])
    assert result["n_opp"] == 1 and result["opp_max"] == 3 / 16
    np.testing.assert_array_equal(result["force"], 0)


def test_saddle_distance_and_pruning(native_contact: ModuleType) -> None:
    # The lower surface is z=uv, with an identical surface 3 units up.
    # Starting at u=v=1/4, step along the normal by (-1/8,-1/8,1/2).
    # Any move (s,t) of the foot costs s²+t²-st+(delta z)² in distance².
    u, v, w = (2 * gmsh_hex_vertices() - 1).T
    xyz = np.column_stack((u, v, u * v + 1.5 * (1 + w)))
    xyz = np.vstack((xyz, [1 / 8, 1 / 8, 9 / 16]))
    args = (native_contact, xyz, np.arange(8)[None], np.asarray(HEX_FACES[:2]))
    full, bounded = (_overlap(*args, topk=k) for k in (0, 1))
    for result in (full, bounded):
        assert result["n_opp"] == 1 and result["opp_max"] == pytest.approx(np.sqrt(9 / 32))
        assert result["passive_forward_cp"]["unverified"] == 0
    assert bounded["passive_forward_cp"]["evals"] < full["passive_forward_cp"]["evals"]
    # A centroid shortlist alone cannot certify nodal contact.
    with pytest.raises(ValueError, match="needs the feature search"):
        _overlap(*args, features=False, topk=1)


@pytest.mark.parametrize("topk", [0, 1])
def test_unresolved_edge_distance(native_contact: ModuleType, topk: int) -> None:
    # Two triangular faces fold onto the same side of their common edge.
    # Their opposite normals cancel at the closest point (0,0,0).
    cells = np.array([[0, 2, 1, 4], [1, 3, 0, 5], [6, 7, 8, 9]])
    faces = cells[:, [0, 2, 1]]
    folded = [(0, -1, 0), (0, 1, 0), (1, 0, 0), (2, 0, 0), (0, 0, 0.125), (0, 0, -0.125)]
    point = (0, 0, 1)
    # A third face can establish overlap only if strictly closer than
    # the fold, including the roundoff allowances of both certificates.
    for h in (0.75, np.spacing(1.0), 0.0, -0.25):
        patch = [(-1, -1, h), (1, -1, h), (0, 1, h), (0, 0, h + 1)]
        xyz = np.array([*folded, *patch, point], float)
        if h == 0.75:
            result = _overlap(native_contact, xyz, cells, faces, topk=topk)
            assert result["n_opp"] == 1 and result["opp_max"] == 1 - h
        else:
            with pytest.raises(native_contact.ContactFeatureGeometryUnresolved):
                _overlap(native_contact, xyz, cells, faces, topk=topk)
