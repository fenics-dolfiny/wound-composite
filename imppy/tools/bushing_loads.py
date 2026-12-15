"""Summarize a bushing load file and export one CSV table per bushing.

Example::

    python -m imppy.tools.bushing_loads run/bushing_loads.npz --csv run/csv

``python -m imppy ... --bushing-loads`` writes the file. Each CSV row is
one accepted increment: the interval [lower, upper], the mean force and
moment over it, the impulse, the centre of mass and mass at the time
level, the velocity and angular velocity after the kick, the kinetic
energy and its part beyond the rigid motion, the rms distance from the
rigid fit and the removed mass. The inertia tensors and rotations stay in
the .npz file.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from imppy.loads import FORMAT, VERSION, history_shapes, validate_names

COLUMNS = (
    "time_s,lower_s,upper_s,fx_N,fy_N,fz_N,mx_Nm,my_Nm,mz_Nm,"
    "jx_Ns,jy_Ns,jz_Ns,cx_m,cy_m,cz_m,mass_kg,vx_m/s,vy_m/s,vz_m/s,"
    "wx_rad/s,wy_rad/s,wz_rad/s,kinetic_J,nonrigid_kinetic_J,nonrigid_rms_m,"
    "removed_mass_kg"
)


def load(path: Path) -> dict[str, np.ndarray]:
    """Read and validate the expected arrays in a bushing load archive."""
    with np.load(path, allow_pickle=False) as data:
        version = np.asarray(data.get("version"))
        if (
            str(data.get("format")) != FORMAT
            or version.shape != ()
            or version.dtype.kind not in "iu"
            or version.item() != VERSION
        ):
            raise ValueError(f"{path} is not a version {VERSION} bushing load file")
        names = np.asarray(data.get("names"))
        time = np.asarray(data.get("time"))
        if names.ndim != 1 or names.dtype.kind != "U" or time.ndim != 1:
            raise ValueError("expected vectors of bushing names and times")
        validate_names(names.tolist())
        shapes = history_shapes(len(time), len(names))
        metadata = np.asarray(data.get("metadata"))
        if (
            metadata.shape
            or metadata.dtype.kind != "U"
            or not isinstance(json.loads(str(metadata)), dict)
        ):
            raise ValueError("load metadata must contain a JSON object")
        arrays = dict(format=data["format"], version=version, names=names, metadata=metadata)
        for key, shape in shapes.items():
            value = np.asarray(data.get(key))
            if (
                value.shape != shape
                or value.dtype.kind not in "iuf"
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"expected a finite {key} array of shape {shape}")
            arrays[key] = value.astype(np.float64, copy=False)
    if np.any(arrays["upper"] <= arrays["lower"]):
        raise ValueError("load intervals must be positive")
    return arrays


def export_csv(arrays: dict[str, np.ndarray], directory: Path) -> list[Path]:
    """Write one CSV file per bushing into ``directory``."""
    validate_names(arrays["names"].tolist())
    directory.mkdir(parents=True, exist_ok=True)
    width = (arrays["upper"] - arrays["lower"])[:, None, None]
    force = arrays["impulse"] / width
    moment = arrays["angular_impulse"] / width
    paths = []
    for index, name in enumerate(arrays["names"]):
        table = np.column_stack(
            (
                arrays["time"],
                arrays["lower"],
                arrays["upper"],
                force[:, index],
                moment[:, index],
                arrays["impulse"][:, index],
                arrays["centre"][:, index],
                arrays["mass"][:, index],
                arrays["velocity"][:, index],
                arrays["angular_velocity"][:, index],
                arrays["kinetic_energy"][:, index],
                arrays["nonrigid_kinetic_energy"][:, index],
                arrays["nonrigid_displacement"][:, index],
                arrays["removed_mass"][:, index],
            )
        )
        path = directory / f"{name}.csv"
        np.savetxt(path, table, delimiter=",", header=COLUMNS, comments="", fmt="%.10e")
        paths.append(path)
    return paths


def summary(arrays: dict[str, np.ndarray]) -> str:
    """Return a short text summary per bushing.

    Mass and principal moments of inertia at the start of the record,
    impulse, peak force, and the largest removed mass and rms distance
    from the rigid fit.
    """
    width = (arrays["upper"] - arrays["lower"])[:, None, None]
    force = arrays["impulse"] / width
    metadata = json.loads(str(arrays["metadata"]))
    n = len(arrays["time"])
    interval = f" from {arrays['lower'][0]:.6g} to {arrays['upper'][-1]:.6g} s" if n else ""
    lines = [
        f"{n} increments{interval}; frame: {metadata.get('frame')}; "
        f"status: {metadata.get('status', 'not recorded')}",
    ]
    if not n:
        return lines[0]
    for index, name in enumerate(arrays["names"]):
        magnitude = np.linalg.norm(force[:, index], axis=1)
        peak = int(np.argmax(magnitude))
        total = arrays["impulse"][:, index].sum(axis=0)
        principal = np.linalg.eigvalsh(arrays["reference_inertia"][index])
        removed = arrays["removed_mass"][:, index]
        rms = arrays["nonrigid_displacement"][:, index]
        lines.append(
            f"{name}: mass {arrays['reference_mass'][index]:.4g} kg, principal inertia "
            f"{np.array2string(principal, precision=4)} kg m^2; "
            f"impulse [N s] = {np.array2string(total, precision=4)}; "
            f"peak |F| = {magnitude[peak]:.4g} N "
            f"at {arrays['time'][peak]:.4g} s; "
            f"removed {removed.max():.3g} kg; "
            f"rms off rigid fit {rms.max():.3g} m"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line summary and optional CSV export."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", type=Path, help="bushing_loads.npz written by the driver")
    parser.add_argument("--csv", type=Path, help="directory for one CSV table per bushing")
    args = parser.parse_args(argv)
    arrays = load(args.file)
    print(summary(arrays))
    if args.csv is not None:
        for path in export_csv(arrays, args.csv):
            print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
