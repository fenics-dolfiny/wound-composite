"""Gmsh planar partitions and the original IMPPY occupied-layer geometry.

Only physical shaft/flange circles partition the target. Numerical
refinement requests never add material interfaces. Projectile rings,
profiles, divisions and discrete tilt standoff are built from the resolved
geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from imppy.config import BulletZone, Config

_FACES = {
    4: ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)),
    5: ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)),
    6: ((0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)),
}


@dataclass(frozen=True, slots=True)
class LayerPlan:
    levels: tuple
    kinds: tuple
    occupancy: dict


def target_layers(cfg: Config) -> LayerPlan:
    """Return the target layer planes and occupancy, in metres."""
    g, a = cfg.geometry, cfg.assembly
    if g.target == "plate":
        return LayerPlan(
            tuple(g.plate_t * k / g.nz_plate for k in range(g.nz_plate + 1)),
            ("plate_lower",) * g.nz_plate,
            {z: ("plate",) * g.nz_plate for z in ("outer", "annular", "core")},
        )
    if g.target != "assembly":
        raise ValueError("target must be plate or assembly")
    planes: tuple[float, ...]
    counts: tuple[int, ...]
    kinds: tuple[str, ...]
    T, hb, lb = g.plate_t, a.flange_thickness, a.shaft_length
    if a.bushing_profile == "two_flange":
        planes = (0.0, T, T + hb, T + hb + lb, T + 2 * hb + lb, 2 * T + 2 * hb + lb)
        kinds = ("plate_lower", "flange", "shaft", "flange", "plate_upper")
        counts = (g.nz_plate, a.nz_flange, a.nz_shaft, a.nz_flange, g.nz_plate)
    elif a.bushing_profile == "four_flange":
        gap, seating = a.flange_pair_gap, a.plate_seating
        if seating == "end_faces":
            f1 = T + hb
            p1 = f1 + gap
            s0 = p1 + hb
            s1 = s0 + lb
            f3 = s1 + hb
            p2 = f3 + gap
            end = p2 + hb
            planes = (0.0, T, f1, p1, s0, s1, f3, p2, end, end + T)
            kinds = (
                "plate_lower",
                "flange",
                "clearance",
                "flange",
                "shaft",
                "flange",
                "clearance",
                "flange",
                "plate_upper",
            )
            counts = (
                g.nz_plate,
                a.nz_flange,
                a.nz_pair_clearance,
                a.nz_flange,
                a.nz_shaft,
                a.nz_flange,
                a.nz_pair_clearance,
                a.nz_flange,
                g.nz_plate,
            )
        elif seating in ("centered", "inner_flange"):
            if T > gap:
                raise ValueError("plate thickness exceeds flange pair gap")
            clearance = (gap - T) * (0.5 if seating == "centered" else 1.0)
            inner = clearance if seating == "centered" else 0.0
            s0 = T + inner + hb
            if seating == "centered":
                p2 = 2 * hb + gap + lb
                planes = (
                    -hb - clearance,
                    -clearance,
                    0.0,
                    T,
                    T + clearance,
                    s0,
                    p2 - clearance - hb,
                    p2 - clearance,
                    p2,
                    p2 + T,
                    p2 + T + clearance,
                    p2 + T + clearance + hb,
                )
            else:
                s1 = s0 + lb
                p2 = s1 + hb
                planes = (
                    -hb - clearance,
                    -clearance,
                    0.0,
                    T,
                    T,
                    s0,
                    s1,
                    p2,
                    p2,
                    p2 + T,
                    p2 + T + clearance,
                    p2 + T + clearance + hb,
                )
            kinds = (
                "flange",
                "clearance",
                "plate_lower",
                "clearance",
                "flange",
                "shaft",
                "flange",
                "clearance",
                "plate_upper",
                "clearance",
                "flange",
            )
            counts = (
                a.nz_flange,
                a.nz_pair_clearance,
                g.nz_plate,
                a.nz_pair_clearance,
                a.nz_flange,
                a.nz_shaft,
                a.nz_flange,
                a.nz_pair_clearance,
                g.nz_plate,
                a.nz_pair_clearance,
                a.nz_flange,
            )
        else:
            raise ValueError("unknown four-flange plate seating")
    else:
        raise ValueError("unknown bushing profile")
    levels, layers = [planes[0]], []
    for segment, (left, right, kind, count) in enumerate(zip(planes, planes[1:], kinds, counts)):
        if (
            left == right
            and kind == "clearance"
            and a.bushing_profile == "four_flange"
            and a.plate_seating != "end_faces"
        ):
            authored_width = clearance if segment in (1, 9) else inner
            if authored_width == 0.0:
                continue
        if not (
            math.isfinite(left)
            and math.isfinite(right)
            and right > left
            and type(count) is int
            and count > 0
        ):
            raise ValueError("invalid or unrepresentable assembly layers")
        for i in range(1, count + 1):
            z = right if i == count else left + (right - left) * (i / count)
            if not z > levels[-1]:
                raise ValueError("unrepresentable layer thickness")
            levels.append(z)
            layers.append(kind)
    occupancy = {}
    for zone in ("outer", "annular", "core"):
        region: str | None
        material = []
        for kind in layers:
            if kind.startswith("plate_"):
                region = (
                    "shaft"
                    if zone == "core"
                    and a.bushing_profile == "four_flange"
                    and a.plate_seating != "end_faces"
                    else "plate"
                )
            elif kind == "flange":
                region = None if zone == "outer" else "flange"
            else:
                region = "shaft" if zone == "core" else None
            material.append(region)
        occupancy[zone] = tuple(material)
    return LayerPlan(tuple(levels), tuple(layers), occupancy)


def axis_rotation(axis: tuple[float, ...]) -> tuple[npt.NDArray[np.float64], ...]:
    """Stable Rodrigues map from +z to the authored projectile axis."""
    n = np.asarray(axis, dtype=np.float64)
    if n.shape != (3,) or not np.isfinite(n).all():
        raise ValueError("invalid projectile axis")
    scale = float(np.max(np.abs(n)))
    if not scale:
        raise ValueError("projectile axis cannot be zero")
    n = n / scale
    n /= np.linalg.norm(n)
    c = float(np.clip(n[2], -1.0, 1.0))
    s = math.hypot(float(n[0]), float(n[1]))
    if s == 0.0:
        return (np.eye(3) if c > 0.0 else np.diag([1.0, -1.0, -1.0])), n
    k = np.array([-n[1], n[0], 0.0]) / s
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + s * K + (1.0 - c) * (K @ K), n


def projectile_mesh(
    cfg: Config, tip: BulletZone
) -> tuple[
    npt.NDArray[np.float64],
    dict[int, npt.NDArray[np.int64]],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Original ring vertices and conforming linear Gmsh volume cells.

    Untruncated hemispheres split annular cross sections into triangles for
    all axial layers, so wedge tops match apex tetrahedra. This retains the
    original vertices while fixing the quad/two-triangle cap interface.
    Flat, cone and truncated-hemisphere profiles retain hex/wedge cells.
    """
    g = cfg.geometry
    R, L, cap = g.bullet_r, g.l_bullet, tip.z
    apex = not g.flat_nose and g.nose_type != "cone" and cfg.mesh.tip_truncation == 0.0
    if g.flat_nose:
        shoulder = cap
        base = cap - L
        levels = [base + (cap - base) * j / g.nz_cyl_bullet for j in range(g.nz_cyl_bullet + 1)]
        radii = [R] * len(levels)
    else:
        shoulder = cap - g.nose_len if g.nose_type == "cone" else cap + cfg.mesh.tip_truncation - R
        base = shoulder - L
        levels = [
            base + (shoulder - base) * j / g.nz_cyl_bullet for j in range(g.nz_cyl_bullet + 1)
        ]
        if g.nose_type == "cone":
            levels += [
                shoulder + g.nose_len * j / (g.nz_hemi_bullet - 1)
                for j in range(1, g.nz_hemi_bullet)
            ]
            radii = [
                R if z <= shoulder + 1e-15 else R + (g.tip_r - R) * (z - shoulder) / g.nose_len
                for z in levels
            ]
        elif apex:
            levels += [
                shoulder + R * math.sin(j / g.nz_hemi_bullet * math.pi / 2.0)
                for j in range(1, g.nz_hemi_bullet)
            ]
            radii = [
                R if z <= shoulder + 1e-15 else math.sqrt(max(R**2 - (z - shoulder) ** 2, 0.0))
                for z in levels
            ]
        else:
            levels += [
                shoulder + (cap - shoulder) * j / (g.nz_hemi_bullet - 1)
                for j in range(1, g.nz_hemi_bullet)
            ]
            radii = [
                R if z <= shoulder + 1e-15 else math.sqrt(max(R**2 - (z - shoulder) ** 2, 0.0))
                for z in levels
            ]
    fractions = (
        [1.0]
        if g.nr_bullet == 1
        else [
            g.core_fraction + (1.0 - g.core_fraction) * i / (g.nr_bullet - 1)
            for i in range(g.nr_bullet)
        ]
    )
    angles = [2 * math.pi * k / g.ntheta_bullet for k in range(g.ntheta_bullet)]
    rotation, axis = axis_rotation(tip.axis_dir)
    shift = 0.0
    if not np.array_equal(rotation, np.eye(3)):
        radial_z = max(rotation[2, 0] * math.cos(t) + rotation[2, 1] * math.sin(t) for t in angles)
        shift = -max(
            0.0,
            max(r * max(radial_z, 0.0) + rotation[2, 2] * (z - cap) for z, r in zip(levels, radii)),
        )
    points: list[tuple[float, float, float]]
    points, rows = [], {}
    for j, (z, r) in enumerate(zip(levels, radii)):
        rows[0, 0, j] = len(points)
        points.append((0.0, 0.0, z - cap))
        for i, f in enumerate(fractions, 1):
            for k, t in enumerate(angles):
                rows[i, k, j] = len(points)
                points.append((r * f * math.cos(t), r * f * math.sin(t), z - cap))

    def vertex(i: int, k: int, j: int) -> int:
        return rows[i, k % g.ntheta_bullet, j] if i else rows[0, 0, j]

    cross: list[tuple[tuple[int, int], ...]] = []
    for k in range(g.ntheta_bullet):
        kn = (k + 1) % g.ntheta_bullet
        cross.append(((0, 0), (1, k), (1, kn)))
        for i in range(2, g.nr_bullet + 1):
            q = ((i - 1, k), (i, k), (i, kn), (i - 1, kn))
            cross.extend(((q[0], q[1], q[2]), (q[0], q[2], q[3])) if apex else (q,))
    cells: dict[int, list[list[int]]] = {4: [], 5: [], 6: []}
    for j in range(len(levels) - 1):
        for loop in cross:
            cells[6 if len(loop) == 3 else 5].append(
                [vertex(i, k, j) for i, k in loop] + [vertex(i, k, j + 1) for i, k in loop]
            )
    if apex:
        point = len(points)
        points.append((0.0, 0.0, 0.0))
        last = len(levels) - 1
        cells[4] = [[vertex(i, k, last) for i, k in loop] + [point] for loop in cross]
    coordinates = np.asarray(points) @ rotation.T + np.array([tip.x, tip.y, cap + shift])
    return (
        coordinates,
        {
            kind: np.asarray(value, dtype=np.int64).reshape(-1, {4: 4, 5: 8, 6: 6}[kind])
            for kind, value in cells.items()
            if value
        },
        rotation,
        axis,
    )


def _refinement_requests(cfg: Config) -> tuple[tuple[float, ...], ...]:
    requests = list(cfg.mesh.refinement_zones)
    if cfg.geometry.target == "assembly":
        a = cfg.assembly
        for cx, cy in a.centers:
            requests.extend(
                (
                    (cx, cy, a.shaft_radius, 2 * a.shaft_radius / a.n_shaft),
                    (cx, cy, a.flange_radius, 2 * (a.flange_radius - a.shaft_radius) / a.n_flange),
                )
            )
    return tuple(sorted(set(requests)))


def _radial_size(
    requests: tuple[tuple[float, ...], ...], rf: float, hf: float, h: float, x: float, y: float
) -> float:
    result = h
    for cx, cy, r, size in requests:
        d = math.hypot(x - cx, y - cy)
        ring = r * rf if rf > 1.0 else r
        ring_size = min(h, size * hf) if rf > 1.0 else size
        size = min(size, h)
        ring_size = min(ring_size, h)
        if d <= r:
            local = size
        elif d <= ring:
            f = (d - r) / (ring - r)
            local = (1.0 - f) * size + f * ring_size
        else:
            local = min(h, ring_size + 0.3 * (d - ring))
        result = min(result, local)
    return result


def refinement_size(cfg: Config, x: float, y: float, *, outer: float | None = None) -> float:
    """Return the radial size requests' minimum with 0.3 grading."""
    h = float(cfg.mesh.h_outer_plate if outer is None else outer)
    return _radial_size(
        _refinement_requests(cfg),
        cfg.geometry.ring_radius_factor,
        cfg.geometry.ring_h_factor,
        h,
        x,
        y,
    )


def _surface_mesh(
    gmsh: ModuleType, cfg: Config, h: float, recombine: bool
) -> tuple[npt.NDArray[np.float64], list[tuple[Any, ...]]]:
    g, a = cfg.geometry, cfg.assembly
    gmsh.model.add("IMPPY_target_surface")
    occ = gmsh.model.occ
    rectangle = occ.addRectangle(-g.plate_lx / 2.0, -g.plate_ly / 2.0, 0.0, g.plate_lx, g.plate_ly)
    disks: list[int] = []
    if g.target == "assembly":
        for cx, cy in a.centers:
            disks.extend(
                (
                    occ.addDisk(cx, cy, 0.0, a.shaft_radius, a.shaft_radius),
                    occ.addDisk(cx, cy, 0.0, a.flange_radius, a.flange_radius),
                )
            )
    zones = {}
    if disks:
        fragments, mapping = occ.fragment([(2, rectangle)], [(2, tag) for tag in disks])
        for dim, tag in fragments:
            if dim != 2:
                continue
            zone = "outer"
            for i in range(len(a.centers)):
                if (2, tag) in mapping[1 + 2 * i]:
                    zone = "core"
                    break
                if (2, tag) in mapping[2 + 2 * i]:
                    zone = "annular"
            zones[tag] = zone
    else:
        zones[rectangle] = "outer"
    occ.synchronize()
    for option, value in (
        ("ElementOrder", 1),
        ("MeshSizeMax", h),
        ("MeshSizeFromPoints", 0),
        ("MeshSizeFromCurvature", 0),
        ("MeshSizeExtendFromBoundary", 0),
    ):
        gmsh.option.setNumber("Mesh." + option, value)
    requests = _refinement_requests(cfg)
    rf, hf = g.ring_radius_factor, g.ring_h_factor
    gmsh.model.mesh.setSizeCallback(
        lambda dim, tag, x, y, z, lc: _radial_size(requests, rf, hf, h, x, y)
    )
    if recombine:
        for tag in zones:
            gmsh.model.mesh.setRecombine(2, tag)
    gmsh.model.mesh.generate(2)
    if g.optimize_2d:
        gmsh.model.mesh.optimize("Laplace2D")
    tags, coordinates, _ = gmsh.model.mesh.getNodes()
    coordinates = np.asarray(coordinates).reshape(-1, 3)
    lookup = {int(tag): i for i, tag in enumerate(tags)}
    cells = []
    for tag, zone in zones.items():
        kinds, _, nodes = gmsh.model.mesh.getElements(2, tag)
        for kind, flat in zip(kinds, nodes):
            if int(kind) not in (2, 3):
                raise RuntimeError("target needs linear triangle/quad surface cells")
            for row in np.asarray(flat).reshape(-1, 3 if int(kind) == 2 else 4):
                cell = [lookup[int(v)] for v in row]
                xy = coordinates[cell, :2]
                area = np.dot(xy[:, 0], np.roll(xy[:, 1], -1)) - np.dot(
                    xy[:, 1], np.roll(xy[:, 0], -1)
                )
                if area == 0.0:
                    raise RuntimeError("degenerate target surface cell")
                cells.append((cell if area > 0.0 else cell[::-1], zone))
    gmsh.model.mesh.removeSizeCallback()
    return coordinates[:, :2], cells


def _check_instances(
    groups: list[npt.NDArray[np.float64]], rotations: list[npt.NDArray[np.float64]]
) -> None:
    """Check that no two projectiles' oriented bounds overlap."""
    boxes = []
    padding = 64 * np.finfo(float).eps * max(1.0, max(float(np.max(np.abs(p))) for p in groups))
    for p, R in zip(groups, rotations):
        local = p @ R
        low = local.min(axis=0)
        high = local.max(axis=0)
        boxes.append((R @ ((low + high) * 0.5), R, (high - low) * 0.5))
    for i, (c, R, h) in enumerate(boxes):
        for j, (c2, R2, h2) in enumerate(boxes[:i]):
            # Equal axes already passed configuration's tighter circular
            # cylinder-separation test; square boxes would reject valid
            # diagonally separated circular projectiles.
            if np.array_equal(R, R2):
                continue
            directions = [*R.T, *R2.T, *(np.cross(a, b) for a in R.T for b in R2.T)]
            for n in directions:
                norm = np.linalg.norm(n)
                if norm < 1e-14:
                    continue
                n = n / norm
                reach = np.abs(R.T @ n) @ h + np.abs(R2.T @ n) @ h2
                if abs((c - c2) @ n) > reach + padding:
                    break
            else:
                raise ValueError(
                    f"initial projectile {j}/{i} bounds overlap; bullet/bullet contact "
                    "is not modeled"
                )


def generate_impact_mesh(
    cfg: Config, path: Path | str, *, size: float | None = None, recombine: bool = True
) -> Path:
    """Write the configured target and all projectiles to .msh."""
    import gmsh

    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if gmsh.isInitialized():
        raise RuntimeError("generator requires an unowned Gmsh session")
    h = float(cfg.mesh.h_outer_plate if size is None else size)
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError("mesh size must be finite and positive")
    layers = target_layers(cfg)
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        xy, surface = _surface_mesh(gmsh, cfg, h, bool(recombine))
        points: list[tuple[float, float, float]] = []
        node_map = {}
        volumes = []

        def vertex(v: int, k: int) -> int:
            key = v, k
            if key not in node_map:
                node_map[key] = len(points)
                points.append((*xy[v], layers.levels[k]))
            return node_map[key]

        for loop, zone in surface:
            for k, material in enumerate(layers.occupancy[zone]):
                if material is not None:
                    row = [vertex(v, k) for v in loop] + [vertex(v, k + 1) for v in loop]
                    volumes.append((6 if len(loop) == 3 else 5, row, material, -1, layers.kinds[k]))
        groups, rotations = [], []
        for instance, tip in enumerate(cfg.geometry.bullets_zones):
            xyz, cells, R, _ = projectile_mesh(cfg, tip)
            groups.append(xyz)
            rotations.append(R)
            offset = len(points)
            points.extend(xyz.tolist())
            rows: list[npt.NDArray[np.int64]] | npt.NDArray[np.int64]
            for kind, rows in cells.items():
                volumes.extend(
                    (kind, (row + offset).tolist(), "bullet", instance, "bullet") for row in rows
                )
        if len(groups) > 1:
            _check_instances(groups, rotations)
        xyz = np.asarray(points, dtype=np.float64)
        faces: dict[tuple[int, ...], list[list[int]]] = {}
        for number, (kind, row, _, _, _) in enumerate(volumes):
            for indices in _FACES[kind]:
                loop = [row[i] for i in indices]
                key = tuple(sorted(loop))
                if key in faces:
                    faces[key][1].append(number)
                else:
                    faces[key] = [loop, [number]]
        gmsh.model.add("IMPPY_impact")
        entities = {}
        materials: dict[str, list[int]] = {}
        instances = {}
        for name, instance in sorted({(v[2], v[3]) for v in volumes}):
            entity = gmsh.model.addDiscreteEntity(3)
            entities[name, instance] = entity
            materials.setdefault(name, []).append(entity)
            if instance >= 0:
                instances[instance] = [entity]
        gmsh.model.mesh.addNodes(
            3, next(iter(entities.values())), np.arange(1, len(xyz) + 1), xyz.ravel()
        )
        tags: list[int] | npt.NDArray[np.int64]
        elements: dict[tuple[int, int], tuple[list[int], list[npt.NDArray[np.int64]]]] = {}
        for number, (kind, row, name, instance, _) in enumerate(volumes, 1):
            tags, rows = elements.setdefault((entities[name, instance], kind), ([], []))
            tags.append(number)
            rows.append(np.asarray(row) + 1)
        for (entity, kind), (tags, rows) in elements.items():
            gmsh.model.mesh.addElementsByType(entity, kind, tags, np.asarray(rows).ravel())
        for name, region in materials.items():
            tag = gmsh.model.addPhysicalGroup(3, region)
            gmsh.model.setPhysicalName(3, tag, name)
        for instance, region in instances.items():
            tag = gmsh.model.addPhysicalGroup(3, region)
            gmsh.model.setPhysicalName(3, tag, f"projectile_instance_{instance}")
        g = cfg.geometry
        labels: list[str] | tuple[str, ...]
        boundary: dict[tuple[tuple[str, ...], int], list[npt.NDArray[np.int64]]] = {}
        tolerance = (
            128
            * np.finfo(float).eps
            * max(g.plate_lx, g.plate_ly, abs(layers.levels[0]), abs(layers.levels[-1]))
        )
        bounds = {
            kind: (
                min(layers.levels[k] for k, x in enumerate(layers.kinds) if x == kind),
                max(layers.levels[k + 1] for k, x in enumerate(layers.kinds) if x == kind),
            )
            for kind in ("plate_lower", "plate_upper")
            if kind in layers.kinds
        }
        for loop, owners in faces.values():
            if len(owners) == 2:
                continue
            if len(owners) != 1:
                raise ValueError("nonmanifold generated volume face")
            _, row, name, instance, layer = volumes[owners[0]]
            p = xyz[loop]
            outward = float(
                np.cross(p[1] - p[0], p[-1] - p[0]) @ (p.mean(axis=0) - xyz[row].mean(axis=0))
            )
            if outward == 0.0 or not math.isfinite(outward):
                raise ValueError("degenerate generated exterior face")
            if outward < 0.0:
                loop = loop[::-1]
            if name == "bullet":
                labels = [
                    "bullet_surface",
                    "projectile_surface",
                    f"projectile_instance_{instance}_surface",
                ]
            else:
                labels = ["target_surface"]
                if name != "plate":
                    labels.append("interface_bushing")
                elif g.target == "plate":
                    for axis, value, label in (
                        (2, 0.0, "bottom"),
                        (2, g.plate_t, "top"),
                        (0, -g.plate_lx / 2.0, "left"),
                        (0, g.plate_lx / 2.0, "right"),
                        (1, -g.plate_ly / 2.0, "back"),
                        (1, g.plate_ly / 2.0, "front"),
                    ):
                        if np.all(np.abs(p[:, axis] - value) <= tolerance):
                            labels.append(label)
                            if axis < 2:
                                labels.append("clamp")
                else:
                    low, high = bounds[layer]
                    if np.all(np.abs(p[:, 2] - low) <= tolerance):
                        labels.append("bottom_outer" if layer == "plate_lower" else "bottom_inner")
                        if layer == "plate_lower":
                            labels.append("bottom")
                    elif np.all(np.abs(p[:, 2] - high) <= tolerance):
                        labels.append("top_inner" if layer == "plate_lower" else "top_outer")
                        if layer == "plate_upper":
                            labels.append("top")
                    else:
                        labels.extend(("lateral", "clamp"))
            boundary.setdefault((tuple(sorted(labels)), len(loop)), []).append(np.asarray(loop) + 1)
        regions: dict[str, list[int]] = {}
        next_tag = len(volumes) + 1
        for (labels, width), rows in boundary.items():
            entity = gmsh.model.addDiscreteEntity(2)
            tags = np.arange(next_tag, next_tag + len(rows))
            next_tag += len(rows)
            gmsh.model.mesh.addElementsByType(
                entity, 2 if width == 3 else 3, tags, np.asarray(rows).ravel()
            )
            for label in labels:
                regions.setdefault(label, []).append(entity)
        for label, region in regions.items():
            tag = gmsh.model.addPhysicalGroup(2, region)
            gmsh.model.setPhysicalName(2, tag, label)
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        path.parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def generate_plate_impact(
    cfg: Config, path: Path | str, *, size: float | None = None, recombine: bool = True
) -> Path:
    """Call generate_impact_mesh (compatibility spelling)."""
    return generate_impact_mesh(cfg, path, size=size, recombine=recombine)
