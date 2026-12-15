"""Contact selection across a shared edge and at excluded boundaries."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec

import numpy as np
import pytest
from _contact_fixture import DT, UM, check_force, contact_solver, load_with_slip, sample
from _mesh_fixture import HEX_FACES, configuration, gmsh_hex_vertices, mesh_fixture

from imppy.contact import ACTIVITY_FLOOR, geometry, nts
from imppy.contact.features import (
    RIM_INSIDE,
    RIM_OUTSIDE,
    RIM_UNDECIDED,
    ContactFeatureGeometryUnresolved,
    FeatureBinding,
    FeatureEvidence,
    FeatureTopology,
    feature_binding,
    feature_normal,
)
from imppy.contact.kernels import ContactKernels, cpp_kernels, python_kernels
from imppy.contact.membership import MasterCells, live_master_cells
from imppy.contact.record import SelectionWitness
from imppy.contact.reverse import face_bounds
from imppy.contact.search import _NO_FORWARD_SELECTION, ForwardTrackedSelection
from imppy.contact.selection import ForwardCandidate, ForwardSelectionStage, nodal_forward_complete
from imppy.contact.setup import ContactFaceConnectivity, ContactTopology
from imppy.contact.state import ContactState
from imppy.contact.topology import body_membership_cells
from imppy.geometry.mesh import GmshMesh
from imppy.solver import ExplicitSolver

_ROLES = ("bullet_slave", "plate_slave")


@pytest.fixture(params=_ROLES)
def split(request: pytest.FixtureRequest) -> Iterator[tuple[GmshMesh, str]]:
    role = str(request.param)
    with mesh_fixture(reverse_interior=role == "plate_slave", split_master=True) as mesh:
        yield mesh, role


def _faces(solver: ExplicitSolver, reverse: bool) -> tuple[int, int]:
    """Locate the two opposing faces from reference coordinates."""
    _, topo, _ = solver.contact.runtime.active_inputs()
    loops = topo.bullet_master_el_verts if reverse else topo.master_el_verts
    assert loops is not None
    xyz = solver.mesh.coordinates
    height = xyz[xyz[:, 2] < 0, 2].max() if reverse else 0.0
    positions = {
        i: xyz[loop, 0].mean() for i, loop in enumerate(loops) if np.all(xyz[loop, 2] == height)
    }
    left, right = sorted(positions, key=positions.__getitem__)
    assert positions[left] < 0.00025 < positions[right]
    return left, right


@pytest.mark.parametrize(
    ("corners", "ref"),
    [([0, 1, 3, 4], 1.0), ([0, 1, 3, 4, 5, 7], 0.5), (list(range(8)), 0.125)],
)
def test_master_cell_orientation(corners: list[int], ref: float) -> None:
    from imppy.contact.membership import cell_valid, complete_cell_certificate
    from imppy.fem.validity import EPS_J

    # Uniform thickness scaling gives det(J) / ref = scale everywhere.
    unit = gmsh_hex_vertices()[corners]
    for scale, code in ((1.0, 1), (EPS_J, 2), (0.0, 0), (-1.0, 0)):
        current = unit * [1.0, 1.0, scale]
        assert complete_cell_certificate(current, ref) == code
        assert cell_valid(current, ref) == (code > 0)
    assert complete_cell_certificate(unit, 0.0) == 0
    assert not cell_valid(unit, np.nan)


def test_forward_owner_and_sparse_screen(contact_ops: ContactKernels) -> None:
    x = gmsh_hex_vertices()
    bottom = np.array([0, 3, 2, 1])
    owner = np.arange(8)
    offsets = np.array([0, 4])
    bounds = np.array([[0, 0, 0], [1, 1, 1]], dtype=float)
    args = (x, offsets, bottom, offsets * 2, owner, np.zeros(8), np.ones(1), 0.5, bounds, 1.0, 0.1)
    center, normal, _, eroded, flipped, footprint = contact_ops.forward_owner_geometry(*args)
    # Face activity overrides the inactive vertices.
    np.testing.assert_array_equal(center, [[0.5, 0.5, 0]])
    np.testing.assert_array_equal(normal, [[0, 0, -1]])
    assert not eroded[0] and not flipped[0] and footprint[0]
    for i, invalid in (
        (8, bounds[:1]),
        (2, owner),
        (3, offsets[:1]),
        (5, np.ones(7)),
        (6, np.ones(2)),
    ):
        with pytest.raises(ValueError):
            contact_ops.forward_owner_geometry(*args[:i], invalid, *args[i + 1 :])

    # The remote normal coordinate has no effect on a tangential screen.
    # Only node 1 is queried, so the first row of the index is skipped.
    query = np.array([[0, 0, 0], [1, 0.5, 100]], dtype=float)
    screen = contact_ops.screen_forward_candidates
    shapes = (np.array([1]), query, center, normal, np.array([0.5]), np.array([True]))
    ids = np.array([0, 0])
    rows = np.array([0, 1, 2])
    selected, starts, faces = screen(*shapes, rows, ids)
    assert (selected.tolist(), starts.tolist(), faces.tolist()) == ([1], [0, 1], [0])
    for bad, pool in ((rows[::-1].copy(), ids), (rows, ids + 1), (rows[:0], ids)):
        with pytest.raises(ValueError):
            screen(*shapes, bad, pool)
    with pytest.raises(ValueError):
        screen(np.array([-1]), *shapes[1:], rows, ids)


def test_interior_jacobian_minimum() -> None:
    from imppy.contact.membership import complete_cell_certificate

    # det(J) = z² + a² on [-1, 1]³. All corner values are at least 1.
    x, y, z = (2 * gmsh_hex_vertices() - 1).T
    for a, code in ((0.0, 0), (1 / 64, 2), (1 / 16, 1)):
        twisted = np.column_stack((x * z - a * y, y * z + a * x, z))
        assert complete_cell_certificate(twisted, 1.0) == code


def test_master_membership_exclusion_only() -> None:
    from imppy.contact.membership import INDETERMINATE, OUTSIDE

    points = gmsh_hex_vertices()
    ids = np.array([[0, 1, 3, 4, -1, -1, -1, -1]])
    inside, outside = np.full(3, 0.125), np.full(3, 0.5)
    empty = MasterCells(points, [], [])
    assert not empty.hull_contains(inside) and empty.classify(inside) == OUTSIDE
    hull = MasterCells(points, ids, [4])
    assert hull.hull_contains(inside) and not hull.hull_contains(outside)
    with pytest.raises(RuntimeError, match="reference scales"):
        hull.contains(inside)
    assert MasterCells(points, ids, [4], [1.0]).contains(inside)

    # A reversed cell can exclude points but cannot establish inclusion.
    reversed_cell = MasterCells(points, ids, [4], [-1.0])
    assert reversed_cell.classify(inside, count=False) == INDETERMINATE
    assert reversed_cell.invalid_cells == sum(reversed_cell.classified) == 0
    assert reversed_cell.classify(inside) == INDETERMINATE
    assert reversed_cell.classify(outside) == OUTSIDE
    assert reversed_cell.invalid_cells == 1
    assert reversed_cell.classify([np.nan, 0, 0]) == INDETERMINATE
    points[0, 0] = np.nan
    corrupt = MasterCells(points, ids, [4], [1.0])
    assert corrupt.classify(inside) == INDETERMINATE
    assert corrupt.invalid_cells == 1


def test_exposed_boundary_requires_consistent_volume_and_face_records() -> None:
    from imppy.contact.exposed import ExposedBoundaryUnresolved, serial_scene

    xyz = gmsh_hex_vertices()
    ids = np.array([[0, 1, 3, 4, -1, -1, -1, -1]], dtype=np.int64)
    active = np.array([0], dtype=np.int64)
    topo = create_autospec(
        ContactTopology, instance=True, bullet_master_el_verts=[[0, 1, 3]], reverse_cells=None
    )
    cells = MasterCells(xyz, ids, [4])
    cells.rows = active
    with pytest.raises(ExposedBoundaryUnresolved, match="reverse volume"):
        serial_scene(topo, xyz, cells, active)
    topo.reverse_cells = (active, ids, np.array([4]))
    with pytest.raises(ExposedBoundaryUnresolved, match="reference scales"):
        serial_scene(topo, xyz, cells, active)

    cells = live_master_cells(xyz, topo.reverse_cells, None, xyz)
    scene = serial_scene(topo, xyz, cells, active)
    # Only the base is eligible, but the proof needs all four faces.
    assert set(scene.faces) == {0}
    assert {f["number"] for f in scene.cells[0]["faces"]} == set(range(4))
    topo.bullet_master_el_verts.append([3, 1, 0])
    with pytest.raises(ExposedBoundaryUnresolved, match="duplicate serial"):
        serial_scene(topo, xyz, cells, active)
    topo.bullet_master_el_verts.pop()
    xyz[0, 0] = np.nan
    with pytest.raises(ExposedBoundaryUnresolved, match="nonfinite live material"):
        serial_scene(topo, xyz, cells, active)


def test_surface_rebuild_checks_activity_before_mutation(split: tuple[GmshMesh, str]) -> None:
    mesh, role = split
    runtime = contact_solver(mesh, role, False).contact.runtime
    setup, topo, kernels = runtime.active_inputs()
    xyz = mesh.coordinates
    args = (setup, runtime.state, np.array(1.0), xyz, np.zeros_like(xyz))
    absent = replace(topo, adjacency=None)
    assert nts.rebuild_eroded_surface(runtime.cfg, absent, *args, kernels=kernels, step=0) == (
        None,
        None,
    )
    with pytest.raises(RuntimeError, match="cell_active has shape"):
        nts.rebuild_eroded_surface(runtime.cfg, topo, *args, kernels=kernels, step=0)
    assert topo.surface_events["rebuilds"] == 0


@pytest.mark.parametrize("native", [False, True])
def test_face_preparation(split: tuple[GmshMesh, str], native: bool) -> None:
    mesh, role = split
    reverse = role == "plate_slave"
    solver = contact_solver(mesh, role, native)
    runtime = solver.contact.runtime
    setup, topo, kernels = runtime.active_inputs()
    prepare = nts.fast_rev_precompute if reverse else nts.fast_fwd_precompute
    loops = topo.bullet_master_el_verts if reverse else topo.master_el_verts
    left, right = _faces(solver, reverse)
    xyz = mesh.coordinates
    seam = 0.00025
    left_faces = {i for i, loop in enumerate(loops) if xyz[loop, 0].max() <= seam}
    right_faces = sorted(set(range(len(loops))) - left_faces)
    assert len(left_faces) == len(right_faces) == 5 and left in left_faces and right in right_faces
    threshold = nts.contact_activity_threshold(runtime.cfg)
    nodes = np.ones(len(xyz))
    faces = np.full(len(loops), threshold)

    args = (runtime.cfg, topo, setup, runtime.state)

    def evaluate(
        x: np.ndarray, nodal: np.ndarray, owner: np.ndarray | None = None
    ) -> tuple[list[int], list[int], int, dict[str, int]]:
        masked: list[int] = []
        result = prepare(
            *args, x, nodal, threshold, kernels=kernels, face_act=owner, masked_out=masked
        )
        live = result[0] if reverse else np.flatnonzero(~result[3])
        return live.tolist(), masked, result[4], result[6]

    # The nodes at x=0 belong only to the left cell. Its five exterior
    # faces disappear even though its neighbour shares the seam nodes.
    edge = xyz[:, 0] == 0
    nodes[edge] = 0
    live, masked, eroded, _ = evaluate(xyz, nodes)
    assert live == right_faces and not masked and eroded == 5
    faces[left] = np.nextafter(threshold, 0.0)
    live, masked, eroded, _ = evaluate(xyz, nodes, faces)
    assert len(live) == 9 and left not in live and not masked and eroded == 1

    # Collapse the cell or push one corner past the seam. One face is
    # already inactive and must not also count as a validity exclusion.
    for collapse in (True, False):
        x = xyz.copy()
        if collapse:
            x[edge, 0] = seam
        else:
            corner = next(i for i in loops[left] if edge[i] and xyz[i, 1] == 0)
            x[corner, 0] = 1.5 * seam
        live, masked, eroded, counts = evaluate(x, nodes, faces)
        assert live == right_faces
        assert masked == sorted(left_faces - {left}) and eroded == 1
        assert counts["inverted"] == 1
        assert (counts["degenerate"], counts["folded"]) == ((4, 0) if collapse else (0, 2))

    for invalid in (np.ones(len(faces) + 1), np.full_like(faces, np.nan)):
        with pytest.raises(ValueError, match="activity"):
            evaluate(xyz, nodes, invalid)
    for invalid in (nodes[:-1], np.full_like(nodes, np.inf), np.full_like(nodes, -1.0)):
        with pytest.raises(ValueError, match="activity"):
            evaluate(xyz, invalid)


@pytest.mark.parametrize("native", [False, True])
def test_loop_preparation(split: tuple[GmshMesh, str], native: bool) -> None:
    """Direct geometry check with a split edge and a triangular patch."""
    mesh, role = split
    reverse = role == "plate_slave"
    solver = contact_solver(mesh, role, native)
    runtime = solver.contact.runtime
    setup, topo, kernels = runtime.active_inputs()
    left, right = _faces(solver, reverse)
    nts.ensure_master_contact_cache(topo, setup, runtime.state)
    loops = (topo.bullet_master_el_verts if reverse else topo.master_el_verts_ord[0]).copy()
    xyz = mesh.coordinates
    a, b, c, d = loops[left]
    loops[left] = [a, len(xyz), b, c, d]
    loops[right] = loops[right][:3]
    ref = np.vstack((xyz, (xyz[a] + xyz[b]) * 0.5))
    setup = replace(setup, n_verts=len(ref), ref_coords=ref)
    topo = replace(
        topo, fast_static=[None], reference_checks=[None], face_connectivity=[None, None]
    )
    if reverse:
        topo = replace(topo, bullet_master_el_verts=loops)
    else:
        topo = replace(
            topo,
            master_el_verts=loops,
            master_el_verts_ord=[loops],
            master_neighbors=[None],
            master_ring_ordered=[None],
        )

    # A quarter turn about x maps outward +/-z to -/+y.
    x = ref[:, [0, 2, 1]] * [1, -1, 1]
    nodes = np.ones(len(x))
    nodes[-1] = 0.0
    prepare = nts.fast_rev_precompute if reverse else nts.fast_fwd_precompute
    args = (runtime.cfg, topo, setup, runtime.state, x, nodes, ACTIVITY_FLOOR)
    for owners, kept, lost in ((None, right, left), (np.ones(len(loops)), left, right)):
        if owners is not None:
            owners[lost] = 0.0
        reserve: dict[str, float | list[Any]] = {}
        result = prepare(*args, kernels=kernels, face_act=owners, reserve_out=reserve)
        ids = result[0] if reverse else np.flatnonzero(~result[3])
        owner = reserve["tau_cell"]
        assert result[4] == 1 and lost not in ids and isinstance(owner, (int, float)) and owner >= 0
        row = list(ids).index(kept) if reverse else kept
        centers, normals = result[1:3] if reverse else result[:2]
        np.testing.assert_allclose(centers[row], x[loops[kept]].mean(axis=0), rtol=0, atol=1e-18)
        np.testing.assert_allclose(normals[row], [0, -1 if reverse else 1, 0], rtol=0, atol=1e-14)


def test_shared_edge_normals_by_cell(contact_ops: ContactKernels) -> None:
    """Two right-angled corners touch along the z axis after removal."""
    topology = contact_ops.feature_topology or FeatureTopology
    # Interleave the sides so adjacent rows need not belong together.
    faces = ((0, 1, 2), (1, 0, 3), (0, 1, 4), (1, 0, 5))
    xyz = np.array([(0, 0, -1), (0, 0, 1), (0, 1, 0), (-1, 0, 0), (0, -1, 0), (1, 0, 0)], float)
    diagonal = np.array([1, 1, 0]) / np.sqrt(2.0)
    for other in (11, -1):
        fields = topology(faces, owners=(6, other, other, 6)).geometry(xyz)
        for i, row in enumerate(fields):
            for weights in ([0.5, 0.5, 0.0], [1.0, 0.0, 0.0]):
                if i in (1, 2) and other == -1:
                    # Two unknown owners cannot establish a second pair.
                    with pytest.raises(ContactFeatureGeometryUnresolved):
                        feature_normal(row, weights)
                else:
                    normal = feature_normal(row, weights)
                    assert normal is not None
                    expected = -diagonal if i in (0, 3) else diagonal
                    np.testing.assert_allclose(normal, expected, rtol=0, atol=1e-15)


def _reverse_batch(
    kernels: ContactKernels,
    features: FeatureEvidence,
    points: np.ndarray,
    *,
    topk: int,
    topo: ContactTopology | None = None,
    membership: MasterCells | None = None,
    witness: SelectionWitness | None = None,
    state: ContactState | None = None,
) -> dict[int, tuple[Any, ...]]:
    """Search one window with query IDs starting at 100."""
    xyz = features.coordinates
    assert xyz is not None
    faces = [list(loop) for loop in features.loops]
    if topo is None:
        topo = create_autospec(ContactTopology, instance=True, bullet_master_el_verts=faces)
    quads = np.array([len(f) == 4 for f in faces])
    vertices = np.array([f for f in faces if len(f) == 4], dtype=np.int64).reshape(-1, 4)
    minimum, maximum = face_bounds(faces, xyz)
    geom = nts.ReverseFaceGeometry(
        np.where(quads, np.cumsum(quads) - 1, -1), vertices, xyz[vertices], minimum, maximum
    )
    return nts._reverse_search_batch(
        configuration(contact=dict(role="plate_slave", rev_topk=topk)),
        topo,
        state if state is not None else ContactState(kin_planes=[None]),
        xyz,
        np.arange(len(faces)),
        np.array([xyz[f].mean(axis=0) for f in faces]),
        np.array([kernels.polygon_normal_newell(xyz[f]) for f in faces]),
        geom,
        features,
        np.arange(len(points)) + 100,
        points,
        kernels=kernels,
        return_partials=False,
        membership=membership,
        witness=witness,
    )


def test_batched_search_retries_blocked_faces(contact_ops: ContactKernels) -> None:
    """Retry blocked faces independently for each node in a batch."""
    # Search the two x walls and half the lid. The entire cube still
    # determines whether a projection onto a shared edge is admissible.
    surface = (HEX_FACES[0], (4, 6, 7), *HEX_FACES[2:], (4, 5, 6))
    ids = np.array([5, 1, 3])
    faces = [list(surface[i]) for i in ids]
    xyz = np.vstack(
        [
            gmsh_hex_vertices(),
            (-0.25, 0.5, 0.5),
            (0.25, 0.5, -0.25),
            (0.25, -0.25, -0.25),
            (1.25, 0.5, 0.25),
            (0.625, 0.5, 0.875),
        ]
    )
    topology = (contact_ops.feature_topology or FeatureTopology)(surface, require_closed=True)
    binding = FeatureBinding(topology, surface, faces, ids, tuple(topology.stars(ids)))
    links = ContactFaceConnectivity.from_loops(faces)
    stage = ForwardSelectionStage(
        xyz,
        np.array([xyz[f].mean(axis=0) for f in faces]),
        np.array([contact_ops.polygon_normal_newell(xyz[f]) for f in faces]),
        np.array([1.0, np.sqrt(2.0), 1.0]),
        np.zeros(3, dtype=bool),
        faces,
        dict(fwd_vert_flat=links.vertices, fwd_vert_off=links.offsets),
        binding.evidence(xyz, lanes=np.arange(3)),
        contact_ops,
        dip_factor=1.0,
        h_contact=1.0,
    )
    # A reset must survive both a successful retry and exhaustion.
    cleared = (*_NO_FORWARD_SELECTION[:-1], True)
    tracked = ForwardTrackedSelection([8, 9, 10, 11, 12], {9: cleared, 10: cleared})
    witness: dict[int, list[int]] = {}
    batch = stage.complete(tracked, witness=witness)
    # Below the cube the base blocks both walls. At node 10 the front
    # face also blocks the lid, leaving no admissible candidate.
    # At node 12 the unselected lid triangle blocks the diagonal.
    assert [witness[n][4] for n in tracked.nodes] == [0, 2, 3, 0, 1]
    assert batch.selected[10] == cleared
    normals = np.array([(-1, 0, 0), (0, 0, 1), (1, 0, 0)])
    for node, face, gap in ((8, 0, 0.25), (9, 1, -1.25), (11, 2, 0.25), (12, 2, -0.375)):
        index, d2, support, weights, normal, signed, dip, _, reset = batch.selected[node]
        assert (index, support, reset) == (face, faces[face], node == 9)
        np.testing.assert_allclose(normal, normals[face], rtol=0, atol=1e-14)
        np.testing.assert_allclose([d2, signed, dip], [gap**2, gap, 0], rtol=0, atol=1e-14)
        np.testing.assert_allclose(
            weights @ xyz[support], xyz[node] - gap * normals[face], rtol=0, atol=1e-14
        )

    # No new search is needed for an empty or fully resolved batch.
    for nodes in ([], [8, 9, 11, 12]):
        known = ForwardTrackedSelection(nodes, {n: batch.selected[n] for n in nodes})
        assert known.fallback_nodes == []
        renumbered = known.remap(
            {i: i + 30 for i in range(len(xyz))}, {i: i + 4 for i in range(len(faces))}
        )
        assert renumbered.nodes == [n + 30 for n in nodes]
        for node in nodes:
            face = batch.selected[node][0]
            row = renumbered.selected[node + 30]
            assert row[0] == face + 4 and row[2] == [v + 30 for v in faces[face]]
        kept = stage.complete(known)
        assert kept.global_paths == 0 and set(kept.selected) == set(nodes)

    # The reverse traversal must find the same faces. Its diagnostic
    # rows identify each affected query and count the blocked choices.
    trace = SelectionWitness(1, None, faces, lambda _: False)
    reverse = _reverse_batch(contact_ops, stage.features, xyz[8:], topk=1, witness=trace)
    assert {node: row[4] for node, row in reverse.items()} == {100: 0, 101: 1, 103: 2, 104: 2}
    assert [(row[1], row[25]) for row in trace.select] == [(101, 2), (102, 3), (104, 1)]
    assert trace.dead == 6


def _open_surface(kernels: ContactKernels, faces: list[list[int]]) -> FeatureBinding:
    loops = tuple(map(tuple, faces))
    topology = (kernels.feature_topology or FeatureTopology)(loops)
    ids = np.arange(len(faces))
    return FeatureBinding(topology, loops, faces, ids, tuple(topology.stars(ids)))


def test_reverse_warped_quad(contact_ops: ContactKernels) -> None:
    """Refine the entry and fresh projections on the same saddle."""
    patch = np.array([(-1, -1, 1.0), (1, -1, -1), (1, 1, 1), (-1, 1, -1)])
    features = _open_surface(contact_ops, [[0, 1, 2, 3]]).evidence(patch)
    # On z = uv the query is offset by a times the unscaled normal.
    # Shifting the foot by (s,t) increases squared distance by
    # s² + t² + (delta z)² - 2ast, strictly positive for |a| < 1.
    u, v, a = np.array([(0.25, 0.25, 0.5), (-0.5, 0.25, -0.25), (0.25, 0.5, -0.75)]).T
    normals = np.column_stack((-v, -u, np.ones_like(u)))
    points = np.column_stack((u, v, u * v)) + a[:, None] * normals
    state = ContactState(kin_planes=[None])
    state.rev_entry_normal[101] = np.array([0.0, 0.0, 1.0])
    before = geometry._CP_STATS.copy()
    result = _reverse_batch(contact_ops, features, points, topk=0, state=state)
    assert geometry._CP_STATS["reroute"] - before["reroute"] == len(points)
    assert geometry._CP_STATS["selected_uncertified"] == before["selected_uncertified"]
    for i, n in enumerate(normals):
        gap, verts, weights, unit, face, params, dip = result[100 + i]
        assert face == 0 and dip < 3e-8
        length = np.linalg.norm(n)
        assert gap == pytest.approx(a[i] * length, rel=1e-13)
        np.testing.assert_allclose(params, [u[i], v[i]], rtol=0, atol=2e-9)
        np.testing.assert_allclose(unit, n / length, rtol=0, atol=2e-9)
        assert sum(weights) == pytest.approx(1.0, abs=1e-14)
        np.testing.assert_allclose(weights @ patch[verts], points[i] - a[i] * n, rtol=0, atol=2e-9)


def _folded_surface(kernels: ContactKernels, plane: int) -> tuple[np.ndarray, FeatureBinding]:
    """Fold two triangles onto one side of their edge, normals opposed."""
    faces = [[5, 6, 7], [6, 5, 8]]
    faces.insert(plane, [1, 2, 3, 4])
    xyz = np.zeros((9, 3))
    xyz[1:5] = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1)]
    xyz[5:] = [(0, -1, -1.5), (0, 1, -1.5), (1, 0, -1.5), (2, 0, -1.5)]
    return xyz, _open_surface(kernels, faces)


def test_complete_search_folded_edge(contact_ops: ContactKernels) -> None:
    """A fold can lose only when its distance is provably larger."""
    for plane in (0, 2):
        xyz, binding = _folded_surface(contact_ops, plane)
        faces = binding.selected
        normals = np.array([contact_ops.polygon_normal_newell(xyz[f]) for f in faces])
        eroded = np.zeros(3, dtype=bool)

        def nearest(depth: float) -> tuple[Any, ...] | None:
            xyz[5:, 2] = -depth
            features = binding.evidence(xyz)
            return nodal_forward_complete(
                0, xyz, faces, normals, eroded, features, kernels=contact_ops
            )

        result = nearest(1.5)
        assert result is not None and result[:2] == (plane, 1.0)
        # One floating-point step beyond a tie still overlaps the bounds.
        for depth in (0.5, 1.0, np.nextafter(1.0, 2.0)):
            with pytest.raises(ContactFeatureGeometryUnresolved, match="CONTACT_FEATURE_INVALID"):
                nearest(depth)
        eroded[plane] = True
        with pytest.raises(ContactFeatureGeometryUnresolved, match="CONTACT_FEATURE_INVALID"):
            nearest(1.5)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("topk", [0, 1])
def test_reverse_search_folded_edge(native: bool, topk: int) -> None:
    """Only a provably farther unresolved edge may be discarded."""
    kernels = cpp_kernels() if native else python_kernels()
    for plane in (0, 2):
        xyz, binding = _folded_surface(kernels, plane)
        features = binding.evidence(xyz)
        # The first winner is closer than the second query's tied edge.
        # Charging that edge to the wrong node would hide the ambiguity.
        points = np.array([(0.0, 0.0, -1.125), (0.0, 0.0, 1.0)])
        witness = SelectionWitness(1, None, binding.selected, lambda _: False)
        result = _reverse_batch(kernels, features, points, topk=topk, witness=witness)
        assert witness.sel == [(100, plane, 0.125**2), (101, plane, 4.0)]
        assert [result[n][4] for n in (100, 101)] == [plane, plane]
        # At z = -1.25 the square and fold tie. One floating-point step
        # toward the square still leaves overlapping distance bounds.
        for z in (-1.5, -1.25, np.nextafter(-1.25, 0.0)):
            points[1, 2] = z
            with pytest.raises(ContactFeatureGeometryUnresolved, match="CONTACT_FEATURE_INVALID"):
                _reverse_batch(kernels, features, points, topk=topk)


def _uncertified_edges(kernels: ContactKernels, counter: str) -> ContactKernels:
    """Flag edge projections while keeping their points and distances."""

    def uncertified(*args: Any, **kwargs: Any) -> tuple[Any, ...]:
        result = geometry.face_closest_eval(*args, **kwargs)
        if np.count_nonzero(result[1]) == 2:
            geometry._CP_STATS[counter] += 1
        return result

    return replace(kernels, face_closest_eval=uncertified)


def test_reverse_search_uncertified_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed projection invalidates even a clearly more distant fold."""
    monkeypatch.setattr(geometry, "_CP_STATS", geometry._CP_STATS.copy())
    kernels = _uncertified_edges(python_kernels(), "unverified")
    xyz, binding = _folded_surface(kernels, 0)
    with pytest.raises(RuntimeError, match="CONTACT_CLOSEST_POINT_UNVERIFIED") as failure:
        _reverse_batch(kernels, binding.evidence(xyz), xyz[:1], topk=0)
    assert isinstance(failure.value.__cause__, ContactFeatureGeometryUnresolved)


@pytest.mark.parametrize("incident", [False, True])
def test_complete_search_uncertified_release(incident: bool) -> None:
    """Reject an uncertified face or incident projection before release."""
    with mesh_fixture(split_master=incident) as mesh:
        solver = contact_solver(mesh, "bullet_slave", False)
        runtime = solver.contact.runtime
        setup, _, kernels = runtime.active_inputs()
        loaded = load_with_slip(solver)
        slip = dict(runtime.state.slip_stored_E)
        assert len(slip) == 4 and min(slip.values()) > 0
        saved = solver._checkpoint()
        opening = -2 * setup.h_contact
        faulty = _uncertified_edges(kernels, "unverified" if incident else "cert_fail")
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(geometry, "_CP_STATS", geometry._CP_STATS.copy())
            if incident:
                eligible = FeatureEvidence.eligible

                def check_star(*args: Any, **kwargs: Any) -> bool:
                    kwargs["kernels"] = faulty
                    return eligible(*args, **kwargs)

                patch.setattr(FeatureEvidence, "eligible", check_star)
            else:
                patch.setattr(runtime, "kernels", faulty)
            with pytest.raises(RuntimeError, match=r"complete nearest search.*uncertified"):
                sample(solver, 3, 0.0, opening)
        solver._restore(saved)
        assert dict(runtime.state.slip_stored_E) == slip
        opened = sample(solver, 3, 0.0, opening)
        assert opened["sep_events"] == 4 and opened["n_active"] == 0
        assert opened["sep_E"] + opened["released_Et"] == pytest.approx(
            loaded["stored_contact_energy"], rel=2e-12, abs=0
        )


@pytest.mark.parametrize("native", [False, True])
def test_sticking_pair_crosses_edge(split: tuple[GmshMesh, str], native: bool) -> None:
    mesh, role = split
    reverse = role == "plate_slave"
    sign = -1.0 if reverse else 1.0
    solver = contact_solver(mesh, role, native, rev_topk=1)
    left, right = _faces(solver, reverse)
    state = solver.contact.runtime.state
    sample(solver, 0, -sign * 0.05 * UM, 0.0)
    sample(solver, 1, -sign * 0.05 * UM, 1.25 * UM)
    stiffness = dict(state.engage["Kn"])
    assert len(stiffness) == 4 and min(stiffness.values()) > 0.0
    moving = {node for node in stiffness if mesh.coordinates[node, 0] == 0.00025}
    assert len(moving) == 2
    kn = sum(stiffness.values())
    # Two nodes cross and come back. At an exact tie each must keep
    # the face it approached from. The other two stay on the right.
    for step, (x, near) in enumerate(
        [(-0.025, left), (0.0, left), (0.025, right), (0.05, right), (0.0, right), (-0.025, left)],
        2,
    ):
        diag = sample(solver, step, sign * x * UM, 1.5 * UM)
        expected = {node: near if node in moving else right for node in stiffness}
        assert dict(state.engage["face"]) == expected
        assert dict(state.engage["Kn"]) == stiffness
        assert set(state.slip_history) == set(expected.items()) == set(state.slip_stored_E)
        assert diag["n_active"] == 4
        assert diag["sep_events"] == diag["onset_hist"] == diag["onset_nohist"] == 0
        assert diag["released_Et"] == 0.0
        slip = (x + 0.05) * UM
        depth = 0.5 * UM
        for node, face in expected.items():
            vertices = state.engage["verts"][node]
            weights = state.engage["w"][node]
            xy = mesh.coordinates[node, :2] + np.array([x * UM, 0.0])
            np.testing.assert_allclose(
                weights @ mesh.coordinates[vertices, :2], xy, rtol=0.0, atol=2.0e-18
            )
            np.testing.assert_allclose(
                state.slip_history[node, face], [slip, 0.0, 0.0], rtol=0.0, atol=2.0e-18
            )
        check_force(solver, sign * 0.5 * kn * slip, kn * depth)
        assert diag["stored_contact_energy"] == pytest.approx(
            0.5 * kn * (depth**2 + 0.5 * slip**2), rel=2.0e-11, abs=0.0
        )

    # Remove the left cell. The right face gets a new index but keeps
    # its two springs, their stored energy and the search hints.
    runtime = solver.contact.runtime
    _, topo, _ = runtime.active_inputs()
    loops = topo.bullet_master_el_verts if reverse else topo.master_el_verts
    owners = topo.owner_el_bullet if reverse else topo.owner_el_plate
    vertices_kept = set(loops[right])
    runtime.cells.array[owners[0][left]] = 0.0
    assert runtime.refresh_surface(step=step + 1, report=print, time=step * DT)
    surviving = dict(state.engage["face"])
    assert set(surviving) == stiffness.keys() - moving
    assert set(state.slip_stored_E) == set(surviving.items())
    tracker = state.rev_last_face if reverse else state.last_master_face[0]
    for node, face in surviving.items():
        assert tracker[node] == face and set(loops[face]) == vertices_kept
    lost_kn = sum(stiffness[node] for node in moving)
    assert runtime.energy_transfers.removed_contact == pytest.approx(
        0.5 * lost_kn * (depth**2 + 0.5 * slip**2), rel=2e-11, abs=0
    )


@pytest.mark.parametrize("native", [False, True])
def test_reverse_handover_record(tmp_path: Path, native: bool) -> None:
    # Exhaustive search evaluates the old face on both crossings.
    with mesh_fixture(reverse_interior=True, split_master=True) as mesh:
        solver = contact_solver(mesh, "plate_slave", native, rev_topk=0, output_directory=tmp_path)
        runtime = solver.contact.runtime
        left, right = _faces(solver, True)
        x, _, z = mesh.coordinates.T
        moving = np.flatnonzero((x == 0.00025) & (z == 0))
        assert len(moving) == 2
        # A quarter-micrometre initial overlap creates an unloaded offset.
        motion = UM * np.array(
            [[0.025, 0, 1.25], [0, 0, 1.5], [-0.025, 0, 1.5], [0, 0, 1.5], [0.025, 0, 1.5]]
        )
        for step, (dx, _, dz) in enumerate(motion):
            diag = sample(solver, step, dx, dz)
            runtime.book_step(
                DT, step=step, time=step * DT, initial_energy=1.0, n_deleted=0, diag=diag
            )
        assert runtime.record is not None
        runtime.record.write()
        with np.load(runtime.record.path, allow_pickle=False) as report:
            events, joins, lanes = report["select"], report["select_join"], report["lane"]
        master = np.flatnonzero(z < 0)
        ref = mesh.coordinates[master]

    switches = [
        (s, n, old, new) for s, old, new in ((2, left, right), (4, right, left)) for n in moving
    ]
    # Step, node, handover flag, previous face and final face.
    np.testing.assert_array_equal(
        events[:, [0, 1, 3, 15, 40]], [(s, n, 8, old, new) for s, n, old, new in switches]
    )
    depth = 0.5 * UM
    for (step, node, old, new), joined in zip(switches, joins, strict=True):
        # Joined distances are in metres, candidate distances in m².
        np.testing.assert_allclose(joined, [old, depth, step - 1, 1], rtol=0, atol=2e-18)
        rows = lanes[(lanes[:, 0] == step) & (lanes[:, 1] == node)]
        np.testing.assert_array_equal(rows[:2, 2], [new, old])
        np.testing.assert_allclose(
            rows[:2, 5], [depth**2, depth**2 + (0.025 * UM) ** 2], rtol=1e-11, atol=0
        )

    # Each admission with the offset preserves the current and prior mesh.
    snapshots = sorted(tmp_path.glob("selection_snapshot_*.npz"))
    for path, step in zip(snapshots, (0, 2, 4), strict=True):
        with np.load(path, allow_pickle=False) as data:
            assert data["step"] == step
            np.testing.assert_array_equal(data["master_ids"], master)
            prior = ref + motion[step - 1] if step else np.full_like(ref, np.nan)
            np.testing.assert_allclose(data["master_x"], ref + motion[step], rtol=0, atol=2e-18)
            np.testing.assert_allclose(data["master_x_prev"], prior, rtol=0, atol=2e-18)


@pytest.mark.parametrize("role", _ROLES)
@pytest.mark.parametrize("native", [False, True])
def test_contact_at_activity_floor(role: str, native: bool, tmp_path: Path) -> None:
    reverse = role == "plate_slave"
    with mesh_fixture(reverse_interior=reverse) as mesh:
        solver = contact_solver(mesh, role, native, output_directory=tmp_path)
        runtime = solver.contact.runtime
        setup, topo, _ = runtime.active_inputs()
        assert topo.adjacency is not None
        master = topo.adjacency.el_body == int(reverse)

        # A previous observation keeps unloaded nodes in scope.
        clean = solver._checkpoint()
        sample(solver, 0, 0.0, 0.0)
        runtime.cells.array[master] = ACTIVITY_FLOOR
        free = sample(solver, 1, 0.0, 1.5 * UM)
        assert free["n_active"] == free["stored_contact_energy"] == free["sep_events"] == 0
        assert not runtime.state.engage["face"] and not runtime.state.slip_history
        check_force(solver, 0.0, 0.0)
        assert runtime._pending_record is not None
        count = runtime._pending_record[1]["count"][0]
        # Reverse has no active faces. Forward finds no candidates.
        assert count[5 if reverse else 6] == count[2] == 8

        solver._restore(clean)
        loaded = load_with_slip(solver)
        assert loaded["stored_contact_energy"] > 0
        slip = dict(runtime.state.slip_stored_E)
        assert len(slip) == 4 and min(slip.values()) > 0
        # All master faces are excluded but the material is still present.
        runtime.cells.array[master] = ACTIVITY_FLOOR
        saved = solver._checkpoint()
        reason = "every master face is excluded.*INSIDE" if reverse else "no boundary face"
        with pytest.raises(RuntimeError, match="loaded pair.*" + reason):
            sample(solver, 3, 0.05 * UM, 1.5 * UM)
        solver._restore(saved)
        # Reverse can prove separation from the live volume alone.
        # Forward needs a face even on opening. Restore eligibility
        # and retry beyond the local search radius.
        z = 0.75 * UM
        if not reverse:
            with pytest.raises(RuntimeError, match=r"loaded pair.*no boundary face"):
                sample(solver, 3, 0.05 * UM, z)
            solver._restore(saved)
            runtime.cells.array[master] = nts.contact_activity_threshold(runtime.cfg)
            z = -2 * setup.h_contact
        assert dict(runtime.state.slip_stored_E) == slip
        opened = sample(solver, 3, 0.05 * UM, z)
        assert opened["sep_events"] == 4 and opened["n_active"] == 0
        assert opened["sep_E"] > 0 and opened["released_Et"] > 0
        assert opened["sep_E"] + opened["released_Et"] == pytest.approx(
            loaded["stored_contact_energy"], rel=2e-12, abs=0
        )
        check_force(solver, 0.0, 0.0)
        assert not runtime.state.slip_stored_E and not runtime.state.engage["Kn"]
        idle = sample(solver, 4, 0.05 * UM, z)
        assert idle["sep_events"] == idle["sep_E"] == idle["released_Et"] == 0
        assert opened["deletion_E"] == idle["deletion_E"] == 0


@pytest.mark.parametrize("role", _ROLES)
@pytest.mark.parametrize("native", [False, True])
def test_opposite_overlap_is_force_free(role: str, native: bool) -> None:
    # Only nodes in the diagnostic direction overlap the opposite face.
    with mesh_fixture(reverse_interior=role == "bullet_slave") as mesh:
        solver = contact_solver(mesh, role, native, opposite=True)
        sample(solver, 0, 0.0, 0.0)
        diag = sample(solver, 1, 0.0, 1.25 * UM)
        assert diag["opposite_overlap_measured"]
        assert diag["opposite_overlap_n"] == 4
        assert diag["opposite_overlap_max"] == pytest.approx(0.25 * UM, abs=2.0e-18)
        assert diag["n_active"] == diag["stored_contact_energy"] == 0
        state = solver.contact.runtime.state
        assert not state.engage["last_active"] and not state.slip_history
        np.testing.assert_array_equal(solver.contact.force, 0.0)


@pytest.mark.parametrize("topk", [0, 1], ids=["exhaustive", "bounded"])
@pytest.mark.parametrize("native", [False, True])
def test_reverse_search_tie_and_exclusion(native: bool, topk: int) -> None:
    """Compare exact edge ties with queries one micrometre to each side."""
    with mesh_fixture(reverse_interior=True, split_master=True) as mesh:
        solver = contact_solver(mesh, "plate_slave", native, rev_topk=topk)
        _check_queries(solver)


def _check_queries(solver: ExplicitSolver) -> None:
    cfg = solver.cfg
    runtime = solver.contact.runtime
    setup, topo, kernels = runtime.active_inputs()
    state = runtime.state
    coords = solver.mesh.coordinates
    left, right = _faces(solver, True)
    faces, centers, normals, degenerate, *_ = nts.fast_rev_precompute(
        cfg, topo, setup, state, coords, None, 0.0, kernels=kernels
    )
    height = coords[coords[:, 2] < 0, 2].max()
    # Direct queries have independent IDs, outside the mesh index range.
    ids = np.arange(100, 105, dtype=np.int64)
    points = np.array([[x * 1.0e-3, 0.5e-3, height + UM] for x in (0.249, 0.25, 0.251, 0.25, 0.25)])
    previous = {100: right, 101: right, 102: left, 103: left}
    state.rev_last_face.update(previous)
    binding = feature_binding(topo, kernels, True)

    def query(
        *, masked: bool = False, partials: bool = False, side: int = 1, classify: bool = False
    ) -> tuple[dict[int, tuple[Any, ...]], dict[int, tuple[int, float, int]]]:
        keep = faces != left if masked else np.ones(len(faces), dtype=bool)
        features = binding.evidence(coords, lanes=faces[keep], masked=[left] if masked else [])
        cells = None
        if classify:
            block = body_membership_cells(topo, 1)
            assert block is not None
            cells = live_master_cells(coords, block, None, setup.ref_coords)
        location = points.copy()
        location[:, 2] = height + side * UM
        rim: dict[int, tuple[int, float, int]] = {}
        results = nts.fast_reverse_search(
            cfg,
            topo,
            setup,
            state,
            coords,
            None,
            0.0,
            1.0,
            np.full(3, -1.0),
            np.ones(3),
            faces[keep],
            centers[keep],
            normals[keep],
            degenerate[keep],
            kernels=kernels,
            return_partials=partials,
            queries=nts.ReverseQueryBatch(ids, location),
            features=features,
            rim=rim,
            membership=cells,
        )
        return results, rim

    # A previous face may break an exact tie only. Neither an exact tie
    # nor a search alone may update the stored history.
    results, rim = query()
    assert not rim and set(results) == set(ids)
    canonical = min(left, right)
    for i, face in enumerate((left, right, right, left, canonical)):
        gap, vertices, weights, normal, selected, _, dip = results[int(ids[i])]
        assert selected == face
        assert gap == pytest.approx(UM, abs=2.0e-18)
        assert dip == pytest.approx(0.0, abs=2.0e-18)
        np.testing.assert_allclose(normal, [0.0, 0.0, 1.0], rtol=0.0, atol=2.0e-14)
        projection = weights @ coords[vertices]
        np.testing.assert_allclose(projection, points[i] - [0.0, 0.0, UM], rtol=0.0, atol=2.0e-18)

    partials, _ = query(partials=True)
    for i, winner in enumerate((left, canonical, right, canonical, canonical)):
        filtered, nearest, prior = partials[int(ids[i])]
        assert filtered is None and nearest[1] == winner
        assert nearest[0] == pytest.approx(UM**2, rel=1.0e-11, abs=0.0)
        if i in (1, 3):
            assert prior[1] == previous[int(ids[i])]
        else:
            assert prior is None

    # Mask the left face. Its closest point is now nearer than the
    # available edge at x=249 um, tied at 250 um and farther at 251 um.
    for side, classify, expected in [
        (1, False, RIM_UNDECIDED),
        (1, True, RIM_OUTSIDE),
        (-1, True, RIM_INSIDE),
    ]:
        results, rim = query(masked=True, side=side, classify=classify)
        assert set(rim) == {100, 101, 103, 104}
        kind, extra, reason = rim[100]
        assert kind == expected and reason == 1
        assert extra == pytest.approx((np.sqrt(2.0) - 1.0) * UM, abs=2.0e-18)
        assert results[100][4] == right
        assert results[100][0] == pytest.approx(side * np.sqrt(2.0) * UM, abs=2.0e-18)
        assert results[102][0] == pytest.approx(side * UM, abs=2.0e-18)
    assert dict(state.rev_last_face) == previous


def test_buried_face_is_replaced_by_exposed_surface(contact_ops: ContactKernels) -> None:
    """The nearest face of the overlapping cubes is buried."""
    first = gmsh_hex_vertices()
    xyz = np.vstack([first, first + np.array([0.25, 0.0, 0.0])])
    cell_ids = np.arange(16, dtype=np.int64).reshape(2, 8)
    volume = (np.array([0, 1], np.int64), cell_ids, np.full(2, 8, np.int64))
    vertices = cell_ids[:, np.asarray(HEX_FACES)].reshape(-1, 4)
    loops = vertices.tolist()
    topo = create_autospec(
        ContactTopology,
        instance=True,
        bullet_master_el_verts=loops,
        feature_cache={},
        feature_owners=[None, None],
        feature_surfaces=[None, None],
        reverse_cells=volume,
    )
    faces = np.arange(len(loops), dtype=np.int64)
    features = feature_binding(topo, contact_ops, True).evidence(xyz, lanes=faces)
    p = np.array([[0.1875, 0.5, 0.5]])
    cells = live_master_cells(xyz, volume, None, xyz)
    # x=3/16 lies inside the first cube but outside the second.
    # The nearest individual face is at x=1/4. The union starts at x=0.
    for check, wall in ((None, 0.25), (cells, 0.0)):
        values = _reverse_batch(contact_ops, features, p, topk=1, topo=topo, membership=check)
        gap, nodes, weights, normal, face, _, dip = values[100]
        assert gap == pytest.approx(wall - p[0, 0], abs=1.0e-14)
        np.testing.assert_array_equal(nodes, vertices[face])
        np.testing.assert_allclose(normal, [-1.0, 0.0, 0.0], rtol=0.0, atol=1.0e-14)
        np.testing.assert_allclose(weights, 0.25, rtol=0.0, atol=1.0e-14)
        np.testing.assert_allclose(weights @ xyz[nodes], [wall, 0.5, 0.5], rtol=0.0, atol=1.0e-14)
        assert dip == pytest.approx(0.0, abs=1.0e-14)
        if check is None:
            assert not cells.flips
    assert cells.inside_nodes == {100}
    assert cells.flips[100] == (-0.1875, 0.0, 12, True, False)


def _faulty_search(patch: pytest.MonkeyPatch, reverse: bool, missing: bool) -> None:
    """Drop results or corrupt normals before Python admission."""
    if reverse:
        search = nts.fast_reverse_search

        def reverse_choices(*args: Any, **kwargs: Any) -> dict[int, tuple[Any, ...]]:
            choices = search(*args, **kwargs)
            assert choices
            if missing:
                return {}
            return {node: (*row[:3], np.full(3, np.nan), *row[4:]) for node, row in choices.items()}

        patch.setattr(nts, "fast_reverse_search", reverse_choices)
    else:
        resolve = ForwardSelectionStage.resolve

        def forward_choice(*args: Any, **kwargs: Any) -> ForwardCandidate:
            candidate = resolve(*args, **kwargs)
            row = list(candidate.selected)
            if missing:
                row[0] = -1
            else:
                row[4] = np.full(3, np.nan)
            return replace(candidate, selected=tuple(row))

        patch.setattr(ForwardSelectionStage, "resolve", forward_choice)


def _exclude_nearest(patch: pytest.MonkeyPatch, reverse: bool) -> None:
    """Keep the physical face but mark it ineligible for this step."""
    if reverse:
        prepare_reverse = nts.fast_rev_precompute

        def without_top(*args: Any, **kwargs: Any) -> tuple[Any, ...]:
            ids, centers, normals, deg, count, *rest = prepare_reverse(*args, **kwargs)
            top = int(ids[np.argmax(centers[:, 2])])
            keep = ids != top
            kwargs["masked_out"].append(top)
            return ids[keep], centers[keep], normals[keep], deg[keep], count + 1, *rest

        patch.setattr(nts, "fast_rev_precompute", without_top)
    else:
        prepare_forward = nts.fast_fwd_precompute

        def without_bottom(*args: Any, **kwargs: Any) -> tuple[Any, ...]:
            centers, normals, edges, excluded, count, *rest = prepare_forward(*args, **kwargs)
            bottom = int(np.argmin(centers[:, 2]))
            excluded[bottom] = True
            kwargs["masked_out"].append(bottom)
            return centers, normals, edges, excluded, count + 1, *rest

        patch.setattr(nts, "fast_fwd_precompute", without_bottom)


@pytest.mark.parametrize("role", _ROLES)
@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("missing", "no boundary"),
        ("invalid", "invalid candidate geometry"),
        ("masked", "a retained excluded face"),
    ],
)
def test_unresolved_choice_rejects_loaded_pair(
    role: str, fault: str, reason: str, tmp_path: Path
) -> None:
    """Exercise Python admission with faults at the selection boundary."""
    reverse = role == "plate_slave"

    def inject(patch: pytest.MonkeyPatch) -> None:
        if fault == "masked":
            _exclude_nearest(patch, reverse)
        else:
            _faulty_search(patch, reverse, fault == "missing")

    with mesh_fixture(reverse_interior=reverse) as mesh:
        solver = contact_solver(mesh, role, False, output_directory=tmp_path)
        state = solver.contact.runtime.state
        sample(solver, 0, 0.0, 0.0)
        # Without a load the bad result cannot initiate contact.
        before = solver._checkpoint()
        with pytest.MonkeyPatch.context() as patch:
            inject(patch)
            rejected = sample(solver, 1, 0.0, 1.25 * UM)
            assert rejected["n_active"] == rejected["stored_contact_energy"] == 0
            assert not state.engage["last_active"] and not state.slip_history
            np.testing.assert_array_equal(solver.contact.force, 0.0)
            assert rejected["candidate_invalid"] == (8 if fault == "invalid" else 0)
            pending = solver.contact.runtime._pending_record
            assert pending is not None
            rows = pending[1]["reject"]
            queries = np.flatnonzero((mesh.coordinates[:, 2] >= 0) == reverse)
            np.testing.assert_array_equal(rows[:, 1], queries)
            # Missing candidate, invalid geometry or unresolved masked rim.
            codes = np.full(8, {"missing": 4, "invalid": 5, "masked": 10}[fault])
            if reverse and fault == "masked":
                codes[mesh.coordinates[queries, 2] > 0] = 9  # certified outside
            np.testing.assert_array_equal(rows[:, 3], codes)
            if not reverse:
                assert pending[1]["fcensus"][0, 2] == len(queries)
            if fault == "masked":
                rim = rejected["rim"]["reverse" if reverse else "forward"]
                assert rim[RIM_UNDECIDED] >= 4
        solver._restore(before)
        loaded = sample(solver, 1, 0.0, 1.25 * UM)
        assert loaded["n_active"] == 4
        sample(solver, 2, 0.025 * UM, 1.5 * UM)
        faces = dict(state.engage["face"])
        kn = sum(state.engage["Kn"].values())
        slip = dict(state.slip_stored_E)
        assert len(slip) == 4 and min(slip.values()) > 0.0
        accepted = solver._checkpoint()
        # A loaded spring must not silently disappear as a separation.
        with pytest.MonkeyPatch.context() as patch:
            inject(patch)
            with pytest.raises(RuntimeError, match=f"loaded pair.*unresolved query.*{reason}"):
                sample(solver, 3, 0.05 * UM, 1.5 * UM)
        solver._restore(accepted)
        assert dict(state.engage["face"]) == faces
        assert dict(state.slip_stored_E) == slip
        retry = sample(solver, 3, 0.05 * UM, 1.5 * UM)
        assert retry["n_active"] == 4 and retry["sep_events"] == 0
        check_force(solver, 0.5 * kn * 0.05 * UM, kn * 0.5 * UM)


def test_feature_topology_rejects_bad_connectivity() -> None:
    loop = (0, 1, 2)
    for indices in ((0, 1), (0, 1, 1), (-1, 1, 2), (True, 2, 3)):
        with pytest.raises(ValueError, match="distinct nonnegative"):
            FeatureTopology((indices,))
    with pytest.raises(ValueError, match="duplicate"):
        FeatureTopology((loop, loop[::-1]))
    for owners in ((), (3, 4), (True,), (2**63,)):
        with pytest.raises(ValueError, match="owners"):
            FeatureTopology((loop,), owners=owners)
    topology = FeatureTopology((loop,))
    with pytest.raises(ValueError, match="selected feature face"):
        topology.stars(np.array([-1]))
    with pytest.raises(ValueError, match="invalid feature face"):
        topology.face_fields(1, np.eye(3), frozenset())
    for xyz in (np.eye(2), np.ones((2, 3))):
        with pytest.raises(ValueError, match="coordinate layout"):
            topology.geometry(xyz)
        with pytest.raises(ValueError, match="coordinate layout"):
            topology.face_fields(0, xyz, frozenset())


def test_feature_support_requires_visible_incident_faces() -> None:
    from imppy.contact.features import classify_feature

    ops = python_kernels()
    xyz = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    evidence = _open_surface(ops, [[0, 1, 2], [0, 2, 3]]).evidence(xyz)
    left, right = evidence.loops
    masked = replace(evidence, excluded=frozenset([right]))
    assert evidence.lane_stars() == evidence.stars
    assert masked.lane_stars() == ((left,), (left,))
    weights = np.array([0.5, 0, 0.5])
    delta = np.array([0, 0, 1.0])
    x = delta + xyz[2] / 2
    assert evidence.eligible(0, left, weights, x, 1, kernels=ops)
    for broken, reason in (
        (replace(evidence, stars=None), "missing physical"),
        (replace(evidence, coordinates=None), "missing physical"),
        (replace(evidence, coordinates=xyz[:2]), "out of range"),
        (replace(evidence, excluded=frozenset([left, right])), "misses its incident"),
    ):
        with pytest.raises(ValueError, match=reason):
            broken.eligible(0, left, weights, x, 1, kernels=ops)
    for point, distance, reason in ((x[:2], 1, "coordinates"), (x, -1, "distance")):
        with pytest.raises(ValueError, match=reason):
            evidence.eligible(0, left, weights, point, distance, kernels=ops)
    with pytest.raises(ValueError, match="disagree"):
        evidence.check_normal(0, right, weights)
    with pytest.raises(ValueError, match="disagree"):
        evidence.eligible(0, right, weights, x, 1, kernels=ops)
    with pytest.raises(ValueError, match="disagree"):
        evidence.classify(0, right, weights, delta, 1, 1, 0)
    row = evidence.fields[0]
    for invalid in ([0.0, 0.0, 0.0], [1.0, -1.0, 1.0], [1.0, np.nan, 0.0]):
        with pytest.raises(ValueError, match="weights"):
            feature_normal(row, invalid)
    for direction, d2, reason in (
        (delta[:2], 1, "layout"),
        (delta, -1, "distance"),
        (xyz[1], 1, "ambiguous"),
    ):
        with pytest.raises(ValueError, match=reason):
            classify_feature(row, weights.tolist(), direction, d2, 1, 0)


@pytest.mark.parametrize("role", _ROLES)
def test_contact_birth_requires_support(role: str, tmp_path: Path) -> None:
    reverse = role == "plate_slave"
    with mesh_fixture(reverse_interior=reverse) as mesh:
        solver = contact_solver(mesh, role, False, output_directory=tmp_path)
        runtime = solver.contact.runtime
        sample(solver, 0, 0.0, 0.0)
        before = solver._checkpoint()
        for code in (7, 6, 12):
            _, topo, _ = runtime.active_inputs()
            layer = topo.layer_stiffness[0]
            assert layer is not None and layer.node_Dmax is not None
            # Remove eligibility, reference measure or elastic support
            # in isolation. None can start a normal spring.
            live = np.ones_like(layer.node_Dmax)
            zero = np.zeros_like(live)
            with pytest.MonkeyPatch.context() as change:
                if code == 12:
                    topo.layer_stiffness[0] = replace(layer, node_Dmax=zero)
                else:
                    values = (zero, live, live) if code == 7 else (live, zero, zero)
                    change.setattr(nts, "slave_support", lambda *a, **kw: values)
                diag = sample(solver, 1, 0.0, 1.25 * UM)
            assert diag["n_active"] == diag["stored_contact_energy"] == 0, code
            assert not runtime.state.engage["face"]
            np.testing.assert_array_equal(solver.contact.force, 0.0)
            pending = runtime._pending_record
            assert pending is not None
            reasons = pending[1]["reject"][:, 3]
            assert np.count_nonzero(reasons == code) >= 4
            topo.layer_stiffness[0] = layer
            solver._restore(before)
        assert sample(solver, 1, 0.0, 1.25 * UM)["n_active"] == 4
