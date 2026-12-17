"""Owner certificates and contact normals at shared surface features."""

from types import ModuleType

import numpy as np
import numpy.typing as npt
import pytest
from _mesh_fixture import gmsh_hex_vertices

from imppy.contact import geometry


def _twist(xyz: npt.NDArray[np.float64], lift: float) -> npt.NDArray[np.float64]:
    """Map each section with determinant z² + lift."""
    x, y, z = xyz.T
    return np.column_stack((x * z - y, y * z + lift * x, z))


def test_wedge_interior_witness(native_contact: ModuleType) -> None:
    wedge = gmsh_hex_vertices()[[0, 1, 3, 4, 5, 7]]
    wedge[:, 2] = 2 * wedge[:, 2] - 1
    lifts = np.array([0.25, 2**-12, -0.25])
    cells = np.stack([_twist(wedge, lift) for lift in lifts])
    # The end faces are regular but the middle Bernstein coefficient is
    # negative. A single split exposes the minimum on the middle section.
    ref = np.ones(3)
    verdict, ends, reserve, lower = native_contact.wedge_certificate(cells, ref, max_depth=0)
    np.testing.assert_array_equal(verdict, 0)
    np.testing.assert_allclose(ends, 1 + lifts)
    np.testing.assert_allclose(lower, lifts - 1)
    assert np.all((0 < reserve) & (reserve < lifts[1]))
    verdict, _ = native_contact.wedge_validity(cells, ref, max_depth=1)
    np.testing.assert_array_equal(verdict, [1, 2, -1])
    # A pure sign check accepts the compressed wedge. Only the inverted
    # wedge supplies a point at which the determinant is nonpositive.
    verdict, _, point = native_contact.cell_witness(cells, np.ones((3, 9)), ref, 1, 0.0)
    np.testing.assert_array_equal(verdict, [1, 1, -1])
    assert np.isnan(point[:2]).all()
    x, y, z = point[2]
    assert 0 <= x and 0 <= y and x + y <= 1 and z == 0


def test_mixed_owner_motion(native_contact: ModuleType) -> None:
    cube = gmsh_hex_vertices()
    tet = cube[[0, 1, 3, 4]]
    wedge = cube[[0, 1, 3, 4, 5, 7]]
    # One bottom face per element. The HEX8 needs subdivision to certify
    # both the regular and the folded configuration.
    faces = ([0, 3, 6, 10], [0, 2, 1, 4, 6, 5, 10, 13, 12, 11])
    ids = np.arange(3)
    cells = ([0, 4, 10, 18], np.arange(18))
    scales = (ids, ids, [1.0, 0.5, 1.0])
    topology = native_contact.ForwardTopology(
        18, *faces, np.arange(4), ids, ids[:0], cells + scales
    )
    policy = (None, None, 0.0, [[-8] * 3, [8] * 3], 1.0, 1.0)
    for step, sign in enumerate((1, -1)):
        xyz = np.vstack((tet, wedge + np.array([3, 0, 0]))) * [1, 1, sign]
        xyz = np.vstack((xyz, _twist(2 * cube - 1, sign / 4) + np.array([0, 4, 0])))
        for shift in (0, 1):
            # A common translation and a small change of height preserve
            # the proof. Reversing the orientation must invalidate it.
            current = xyz * [1, 1, 1 + shift * 2**-24] + shift
            result, masked, _ = native_contact.forward_owner_precompute(
                current, *faces, *cells, *policy, *scales, 1e-12, topology
            )
            np.testing.assert_array_equal(masked, sign < 0)
            assert result[-1]["inverted"] == (3 if sign < 0 else 0)
            counts = topology.certificate_cache
            assert counts["recertified"] == 3 * (step + 1)
            assert counts["reused"] == 3 * (step + shift)


def test_feature_indices_cannot_alias(native_contact: ModuleType) -> None:
    # False and True silently select faces 0 and 1 if cast to integers.
    faces = [[0, 1, 2], [2, 1, 3]]
    for row, error in (
        ([False, 1, 2], "Boolean"),
        ([0, 1, 2.5], "integers"),
        (np.array([0, 1, 2**63], np.uint64), "int64"),
    ):
        with pytest.raises(ValueError, match=error):
            native_contact.FeatureTopology([row])
    with pytest.raises(ValueError, match="duplicate"):
        native_contact.FeatureTopology([faces[0], faces[0][::-1]])
    for owners in ([np.bool_(True), 2], [1]):
        with pytest.raises(ValueError, match="owners"):
            native_contact.FeatureTopology(faces, owners=owners)
    topology = native_contact.FeatureTopology(faces)
    with pytest.raises(ValueError, match="Boolean"):
        topology.stars([True])
    with pytest.raises(ValueError, match="Boolean"):
        topology.face_fields(0, np.eye(4, 3), [False])


def test_shared_diagonal_requires_consistent_evidence(native_contact: ModuleType) -> None:
    # Split the cube's bottom face. A point above its diagonal has
    # the same projection on both triangles, in opposite edge order.
    xyz = gmsh_hex_vertices()
    topology = native_contact.FeatureTopology([[0, 1, 2], [0, 2, 3]])
    left, right = topology.geometry(xyz)
    stats = geometry._CP_STATS.copy()
    point = [0.25, 0.25, 1]
    weights = [0.75, 0, 0.25]
    classify = native_contact.classify_feature
    for face, (fields, w) in enumerate(((left, weights), (right, [0.75, 0.25, 0]))):
        assert topology.eligible(xyz, face, w, point, 1, stats)
        assert classify(fields, w, [0, 0, 1], 1, 0, 0) == (1, 0, True)
    for invalid, d2, reason in ((weights, -1, "distance"), (weights[:2], 1, "support")):
        with pytest.raises(ValueError, match=reason):
            topology.eligible(xyz, 0, invalid, point, d2, stats)
    for data, support, d2, reason in (
        (left[:3], weights, 1, "layout"),
        (left, [0, 0, 0], 1, "empty"),
        (left, weights, -1, "distance"),
        (np.zeros_like(left), weights, 1, "nonmanifold"),
    ):
        with pytest.raises(ValueError, match=reason):
            classify(data, support, [0, 0, 1], d2, 0, 0)


def test_point_contact_requires_disjoint_owners(native_contact: ModuleType) -> None:
    # Two tetrahedra meet at the origin. Their outward corner normals
    # cancel if faces from different solids contribute to the same sum.
    xyz = np.vstack((np.zeros(3), np.eye(3), -np.eye(3)))
    loops = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3], [0, 4, 5], [0, 6, 4], [0, 5, 6], [4, 6, 5]]
    for other in (7, 8, -1):
        topology = native_contact.FeatureTopology(
            loops, require_closed=True, owners=[7] * 4 + [other] * 4
        )
        fields = topology.geometry(xyz)
        for i, sign in ((0, -1), (4, 1)):
            args = (fields[i], [1, 0, 0], [1, 1, 1], 3, 0, 0)
            if other == 8:
                np.testing.assert_allclose(fields[i, 0, :3], sign / np.sqrt(3))
                assert native_contact.classify_feature(*args) == (sign * np.sqrt(3), 0, True)
            else:
                with pytest.raises(
                    native_contact.ContactFeatureGeometryUnresolved, match="nonmanifold"
                ):
                    native_contact.classify_feature(*args)


def test_invalid_reference_excludes_only_its_owner(native_contact: ModuleType) -> None:
    cube = gmsh_hex_vertices()
    for certificate, cell in (
        (native_contact.wedge_certificate, cube[[0, 1, 3, 4, 5, 7]]),
        (native_contact.hex_certificate, cube),
    ):
        verdict, minimum, reserve, lower = certificate(np.stack((cell, cell)), [0.0, np.nan])
        np.testing.assert_array_equal(verdict, 0)
        assert np.isposinf(reserve).all() and np.isnan(minimum).all() and np.isnan(lower).all()

    # The tetrahedron has a small positive determinant. Its inward loop
    # must register a flip without being masked like the unscaled HEX8.
    xyz = np.vstack((cube, [0.5, 0.5, -(2**-12)]))
    faces = ([0, 4, 7], [4, 5, 6, 7, 0, 1, 8])
    cells = ([0, 8, 12], [*range(8), 0, 3, 1, 8])
    bounds = [[0, 0, -1], [1, 1, 1]]
    result, masked, reserve = native_contact.forward_owner_precompute(
        xyz, *faces, *cells, None, None, 0, bounds, 1, 1, [0, 1], [0, 1], [0, 1], 1e-12
    )
    np.testing.assert_array_equal(masked, [True, False])
    assert result[-1]["undecided"] == result[-1]["degenerate_el"] == 1
    assert reserve["tau_cell"] == reserve["flip_v2"] == 1
    (row,) = reserve["flip_v2_rows"]
    assert row[:3] == pytest.approx((1, 1, 2**-12))
    assert 0 < row[3] < row[2]


def test_warped_edge_orientation(native_contact: ModuleType) -> None:
    # The patch (u,v,u+2uv) has normal (-1-2v,-2u,1). Its centre normal
    # is orthogonal to the two bottom corner normals, yet +z separates
    # the whole patch. The triangle shares that edge in reverse order.
    xyz = np.array([[-1, -1, 1], [1, -1, -1], [1, 1, 3], [-1, 1, -3], [0, -2, 0]], float)
    quad, tri = [0, 1, 2, 3], [1, 0, 4]
    assert native_contact.quad_face_validity(xyz[None, :4], 1e-12)[0] == 1
    fields = native_contact.FeatureTopology([quad, tri]).geometry(xyz)
    # The triangle's normal has zero y component, so the shared side
    # under a +y offset changes sign at the midpoint on both faces.
    for t, side in ((0.25, 1), (0.75, -1)):
        for row, weights in zip(fields, ([1 - t, t, 0, 0], [t, 1 - t, 0]), strict=True):
            assert native_contact.classify_feature(row, weights, [0, 1, 0], 1, 0, 1) == (
                side,
                0,
                True,
            )
    reversed_tri = native_contact.FeatureTopology([quad, tri[::-1]]).geometry(xyz)
    with pytest.raises(native_contact.ContactFeatureGeometryUnresolved, match="nonmanifold"):
        native_contact.classify_feature(reversed_tri[0], [0.5, 0.5, 0, 0], [0, 0, 1], 1, 0, 1)
