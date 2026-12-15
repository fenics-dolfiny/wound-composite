from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from imppy.loads import BushingLoads, assign_vertex_values


def history() -> BushingLoads:
    rng = np.random.default_rng(7)
    widths = np.array([0.5, 1.0, 1.5, 1.0, 0.5]) * 1e-8
    upper = np.cumsum(widths)
    lower = upper - widths
    n, nb = len(widths), 2
    angle = np.linspace(0.0, 0.1, n)
    rotation = np.zeros((n, nb, 3, 3))
    rotation[:, :, 0, 0] = rotation[:, :, 1, 1] = np.cos(angle)[:, None]
    rotation[:, :, 0, 1], rotation[:, :, 1, 0] = -np.sin(angle)[:, None], np.sin(angle)[:, None]
    rotation[:, :, 2, 2] = 1.0
    inertia = np.diag([2.0, 2.0, 1.0]) * 1e-6
    return BushingLoads(
        names=("bushing_0", "bushing_1"),
        reference_centre=np.array([[0.0, 0.0, 0.02], [0.07, 0.0, 0.02]]),
        reference_mass=np.array([0.014, 0.015]),
        reference_inertia=np.stack([inertia, inertia]),
        axis=np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
        time=lower + 0.5 * widths,
        lower=lower,
        upper=upper,
        impulse=rng.normal(size=(n, nb, 3)),
        angular_impulse=rng.normal(size=(n, nb, 3)),
        centre=rng.normal(size=(n, nb, 3)) * 1e-3,
        velocity=rng.normal(size=(n, nb, 3)),
        mass=np.full((n, nb), 0.014),
        inertia=np.broadcast_to(inertia, (n, nb, 3, 3)).copy(),
        angular_velocity=rng.normal(size=(n, nb, 3)),
        rotation=rotation,
        kinetic_energy=np.full((n, nb), 2.0),
        nonrigid_kinetic_energy=np.full((n, nb), 0.1),
        nonrigid_displacement=np.full((n, nb), 1e-6),
        removed_mass=np.linspace(0.0, 0.007, n)[:, None] * [1.0, 0.0],
        metadata={"frame": "global"},
    )


FIELDS = (
    "reference_centre",
    "reference_mass",
    "reference_inertia",
    "axis",
    "time",
    "lower",
    "upper",
    "impulse",
    "angular_impulse",
    "centre",
    "velocity",
    "mass",
    "inertia",
    "angular_velocity",
    "rotation",
    "kinetic_energy",
    "nonrigid_kinetic_energy",
    "nonrigid_displacement",
    "removed_mass",
)


def test_round_trip(tmp_path: Path) -> None:
    loads = history()
    loads.save(tmp_path / "loads.npz")
    read = BushingLoads.read(tmp_path / "loads.npz")
    assert read.names == loads.names and read.metadata == loads.metadata
    for name in FIELDS:
        assert np.array_equal(getattr(read, name), getattr(loads, name))
    np.testing.assert_allclose(read.force[2], loads.impulse[2] / 1.5e-8)
    np.testing.assert_allclose(read.moment[2], loads.angular_impulse[2] / 1.5e-8)


def test_invalid_files(tmp_path: Path) -> None:
    np.savez(tmp_path / "other.npz", format=np.array("other"), version=np.array(2))
    with pytest.raises(ValueError, match="not a version 2"):
        BushingLoads.read(tmp_path / "other.npz")
    loads = history()
    loads.save(tmp_path / "loads.npz")
    with np.load(tmp_path / "loads.npz") as data:
        arrays = {name: data[name] for name in data.files if name != "inertia"}
    np.savez(tmp_path / "partial.npz", **arrays)
    with pytest.raises(ValueError, match="lacks inertia"):
        BushingLoads.read(tmp_path / "partial.npz")
    with pytest.raises(ValueError, match="shape"):
        BushingLoads(**{**loads.__dict__, "mass": np.ones(3)})
    with pytest.raises(ValueError, match="ordered"):
        BushingLoads(**{**loads.__dict__, "upper": loads.lower.copy()})


def test_rounding_level_overlap_is_accepted() -> None:
    loads = history()
    lower = loads.lower.copy()
    lower[1:] -= 1e-22  # half time levels computed from two sides
    BushingLoads(**{**loads.__dict__, "lower": lower})


def test_invalid_motion_and_failed_save(tmp_path: Path) -> None:
    loads = history()
    with pytest.raises(ValueError, match="finite"):
        replace(loads, impulse=np.full_like(loads.impulse, np.nan))
    with pytest.raises(ValueError, match="unit length"):
        replace(loads, axis=2 * loads.axis)
    with pytest.raises(ValueError, match="unique"):
        replace(loads, names=("same", "same"))
    with pytest.raises(ValueError, match="ordered"):
        replace(loads, time=loads.upper + 1.0)
    with pytest.raises(ValueError, match="mass"):
        replace(loads, mass=-loads.mass)
    path = tmp_path / "previous.npz"
    loads.save(path)
    previous = path.read_bytes()
    with pytest.raises(ValueError):
        replace(loads, metadata={"invalid": np.nan}).save(path)
    assert path.read_bytes() == previous and list(tmp_path.iterdir()) == [path]


def test_resample_preserves_impulse() -> None:
    loads = history()
    edges = np.linspace(-1e-8, 6e-8, 29)
    force, moment = loads.resample(edges)
    width = np.diff(edges)[:, None, None]
    np.testing.assert_allclose((force * width).sum(axis=0), loads.total_impulse(), rtol=1e-12)
    np.testing.assert_allclose(
        (moment * width).sum(axis=0), loads.angular_impulse.sum(axis=0), rtol=1e-12
    )
    # A grid made of the record's own intervals returns the record.
    own, _ = loads.resample(np.r_[loads.lower, loads.upper[-1]])
    np.testing.assert_allclose(own, loads.force, rtol=1e-12)
    with pytest.raises(ValueError, match="increasing"):
        loads.resample([1.0])


def test_at() -> None:
    loads = history()
    force, moment = loads.at(0.6e-8)
    assert np.array_equal(force, loads.force[1]) and np.array_equal(moment, loads.moment[1])
    force, moment = loads.at(1.0)
    assert not force.any() and not moment.any()
    assert np.array_equal(loads.at(loads.lower[2])[0], loads.force[2])
    assert not loads.at(loads.upper[-1])[0].any()
    with pytest.raises(ValueError, match="finite"):
        loads.at(np.nan)


def test_resample_at_fixed_points() -> None:
    """Check a cropped grid and moving lever arms by direct integration."""
    loads = history()
    points = loads.reference_centre + np.array([0.01, 0.02, -0.02])
    edges = np.array([0.1, 0.9, 3.5, 6.0, 7.0]) * 1e-8
    forces, moments = loads.resample(edges, points=points)
    for k, (left, right) in enumerate(pairwise(edges)):
        overlap = np.maximum(0.0, np.minimum(right, loads.upper) - np.maximum(left, loads.lower))
        weight = overlap[:, None, None] / (right - left)
        expected = loads.moment + np.cross(loads.centre - points, loads.force)
        np.testing.assert_allclose(forces[k], (weight * loads.force).sum(axis=0), rtol=1e-13)
        np.testing.assert_allclose(moments[k], (weight * expected).sum(axis=0), rtol=1e-13)
    for grid in ([0, 0], [1, 0], [0, np.inf], [0, np.nan]):
        with pytest.raises(ValueError):
            loads.resample(grid)
    with pytest.raises(ValueError, match="point"):
        loads.resample(edges, points=np.ones((3, 3)))


def test_body_quantities() -> None:
    loads = history()
    # About a fixed point the force adds its lever arm to the moment.
    np.testing.assert_allclose(
        loads.moment_about(loads.reference_centre),
        loads.moment + np.cross(loads.centre - loads.reference_centre, loads.force),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        loads.displacement, loads.centre - loads.reference_centre, rtol=0.0, atol=0.0
    )
    angle = np.linspace(0.0, 0.1, 5)
    np.testing.assert_allclose(loads.current_axis[:, 0], [[0.0, 0.0, 1.0]] * 5, atol=1e-15)
    np.testing.assert_allclose(
        loads.current_axis[:, 1], np.c_[np.cos(angle), np.sin(angle), 0.0 * angle], atol=1e-15
    )
    np.testing.assert_allclose(loads.removed_fraction[-1], [0.5, 0.0], rtol=1e-12)


def test_match_and_assign() -> None:
    import dolfinx
    from mpi4py import MPI

    loads = history()
    mesh = dolfinx.mesh.create_rectangle(
        MPI.COMM_SELF, [np.zeros(2), np.array([0.14, 0.07])], (2, 1)
    )
    centres = mesh.geometry.x
    shift = np.array([0.07, 0.0, -0.02])
    index = loads.match(centres, translation=shift)
    np.testing.assert_allclose(centres[index], loads.reference_centre + shift, atol=1e-15)
    # Two components compare in the plane; three also check the height.
    assert np.array_equal(loads.match(centres, translation=(0.07, 0.0)), index)
    with pytest.raises(ValueError, match="exactly one"):
        loads.match(centres, translation=(0.07, 0.0, 0.0))
    with pytest.raises(ValueError, match="two or three"):
        loads.match(centres, translation=(0.07,))
    with pytest.raises(ValueError, match="exactly one"):
        loads.match(centres, translation=(0.01, 0.0))
    with pytest.raises(ValueError, match="same core centre"):
        loads.match(np.array([[0.035, 0.0, 0.0]]), tolerance=0.05)
    space = dolfinx.fem.functionspace(mesh, ("P", 1, (3,)))
    load = dolfinx.fem.Function(space)
    force, _ = loads.at(0.6e-8)
    assign_vertex_values(load, centres[index], force)
    saved = load.x.array.copy()
    for invalid in (centres[index] + 1.0, centres[index[[0, 0]]]):
        with pytest.raises(ValueError):
            assign_vertex_values(load, invalid, force)
        assert np.array_equal(load.x.array, saved)
    with pytest.raises(ValueError, match="finite"):
        assign_vertex_values(load, centres[index], np.full_like(force, np.nan))
    with pytest.raises(ValueError, match="finite"):
        assign_vertex_values(load, centres[index], force + 1j)
    cube = dolfinx.mesh.create_unit_cube(mesh.comm, 1, 1, 1, dtype=np.float32)
    single_space = dolfinx.fem.functionspace(cube, ("P", 1, (3,)))
    single = dolfinx.fem.Function(single_space, dtype=np.float32)
    with pytest.raises(ValueError, match="range"):
        assign_vertex_values(single, centres[index], np.full_like(force, 1e50))
    scalar = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("P", 1)))
    with pytest.raises(ValueError, match="three-component"):
        assign_vertex_values(scalar, centres[index], force)
    values = load.x.array.reshape(-1, 3)
    coordinates = space.tabulate_dof_coordinates()
    for point, expected in zip(centres[index], force, strict=True):
        row = np.flatnonzero(np.linalg.norm(coordinates - point, axis=1) < 1e-12)
        assert np.array_equal(values[row[0]], expected)
    assert np.count_nonzero(np.abs(values).sum(axis=1)) == len(index)
    # A caller may use a view of the existing load to reorder its rows.
    assign_vertex_values(load, coordinates, values[::-1])
    np.testing.assert_array_equal(load.x.array.reshape(-1, 3), saved.reshape(-1, 3)[::-1])
