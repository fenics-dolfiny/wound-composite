"""Model-validity history, separate from numerical abort policy.

Geometry inputs are already global minima. EQP crossing is agreed across
all ranks before either history changes; sampled J fractions count existing
GPs, including staged deletions. These labels do not authorize a physical
prediction.
"""

import json
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TextIO

import numpy as np
import numpy.typing as npt

from imppy.fem.fields import as_array
from imppy.fem.gauss_points import GpLayout
from imppy.mpi import distributed as ds
from imppy.reporting.output import _accepted_interval_end

if TYPE_CHECKING:
    from typing import TypedDict

    from imppy.config import Config
    from imppy.constitutive.kernels import ConstitutiveKernels
    from imppy.constitutive.runtime import ConstitutiveRuntime
    from imppy.regncontrol.runtime import DeformationMetrics

    class _Crossing(TypedDict):
        channel: str
        time: float
        step: int | None
        accepted_step: int | None
        threshold: float | None
        value: float | None
        location: dict[str, Any] | None
        criterion: str

    class _ValidityReport(TypedDict):
        checked: bool
        crossed: bool | None
        status: str
        first_crossing: _Crossing | None
        channels: dict[str, _Crossing | None]
        channel_coverage: dict[str, dict[str, object]]
        geometry_thresholds: dict[str, float]
        material_strain_limits: dict[str, dict[str, object]]
        accepted_prefix: dict[str, float | None]
        live_state_available: bool
        sampled_J_beyond_fraction_max: float | None
        fraction_sampling_interval: int
        step_indexing: str
        scope: str


FRACTION_SAMPLE_INTERVAL = 500
# Below this size the existing scalar/native scan is cheaper in local
# screens. This changes only the choice of reader, never the crossing
# criterion.
UNBOUNDED_STRAIN_MIN_POINTS = 65536


def _unbounded_strain_limits(
    material: "ConstitutiveRuntime",
    values: npt.NDArray[np.float64],
    limits: npt.NDArray[np.float64],
    *,
    native_path: bool,
) -> bool:
    """Prove this live, ordinary point layout cannot cross a strain limit.

    Card values only select candidates; the writable point limits are
    always read. Unusual or malformed layouts defer to the original reader,
    including its validation. Nothing about point values or activity is
    cached.
    """
    properties = getattr(getattr(material, "cfg", None), "properties", None)
    for body in ("plate", "bullet"):
        declared = getattr(getattr(properties, body, None), "eqp_calib", None)
        if not isinstance(declared, (float, np.floating)) or declared != math.inf:
            return False
    if (
        type(values) is not np.ndarray
        or values.dtype != np.float64
        or type(limits) is not np.ndarray
        or limits.dtype != np.float64
        or limits.ndim != 1
        or limits.shape != values.shape
        or not limits.size
        or limits[0] != math.inf
        or limits[-1] != math.inf
        or np.min(limits) != math.inf
    ):
        return False
    gp = material.gp
    if type(gp) is not GpLayout:
        return False
    offsets = gp.offsets
    if (
        type(offsets) is not np.ndarray
        or offsets.dtype != np.int64
        or offsets.ndim != 1
        or not len(offsets)
        or offsets[0] != 0
        or offsets[-1] != len(values)
        or np.any(offsets[1:] < offsets[:-1])
    ):
        return False
    if material.cfg.active_cells_mutable:
        activity = material.cells.array
        if (
            type(activity) is not np.ndarray
            or activity.dtype != np.float64
            or activity.shape != (len(offsets) - 1,)
        ):
            return False
        if not native_path:
            if (
                type(gp.counts) is not np.ndarray
                or gp.counts.dtype != np.int64
                or not np.array_equal(gp.counts, np.diff(offsets))
            ):
                return False
    elif (
        type(gp.all_active_mask) is not np.ndarray
        or gp.all_active_mask.dtype != bool
        or gp.all_active_mask.shape != values.shape
    ):
        return False
    return True


def _minimum_location(
    material: "ConstitutiveRuntime",
    points: "DeformationMetrics",
    channel: str,
    value: float,
    rank: int,
    element_ids: npt.NDArray[np.int64] | None = None,
) -> dict[str, Any] | None:
    """Locate a cached minimum; never re-evaluate geometry or material.

    Material-hourglass control retains each cell's geometric minimum
    without its attaining point. Report the cell without assigning a
    centroid GP index. Geometry is observed before the return mapping, so
    no current EQP is claimed.
    """
    gp = material.gp
    J = material.kinematics.J[0]
    svd = getattr(points, "svd", None)
    S = None if svd is None else svd.S[0]
    if J is None or not math.isfinite(value):
        return None
    J = np.asarray(J)
    if J.ndim != 1:
        return None
    if S is not None:
        S = np.asarray(S)
        if S.shape != (len(J), 3):
            S = None
    if channel == "J":
        raw = J
    elif S is not None:
        raw = S[:, -1]
    else:
        return None
    effective = raw
    collapse = getattr(points, "collapse_minima", [None])[0]
    if collapse is not None:
        effective = np.asarray(collapse[1 if channel == "J" else 0])
        if effective.shape != raw.shape:
            return None
    existing = gp.active_mask(material.cfg, material.cells)
    matches = np.flatnonzero(existing & (effective == value))
    if not len(matches):
        return None
    point_index = int(matches[0])
    cell_minimum_only = bool(raw[point_index] != value)
    offsets = getattr(gp, "offsets", None)
    cell = point_in_cell = None
    if offsets is not None:
        candidate = int(np.searchsorted(offsets, point_index, side="right") - 1)
        if 0 <= candidate < len(offsets) - 1:
            cell = candidate
            if not cell_minimum_only:
                point_in_cell = point_index - int(offsets[cell])
    body_roles = getattr(gp, "mat_idx", None)
    body = (
        None if body_roles is None else {0: "plate", 1: "bullet"}.get(int(body_roles[point_index]))
    )
    result: dict[str, Any] = dict(
        rank=int(rank),
        cell_local=cell,
        body=body,
        location_kind="cell_point_minimum" if cell_minimum_only else "gauss_point",
        point_local=point_index,
        point_in_cell=point_in_cell,
        index_scope="rank_local",
        value=float(value),
        geometry_time_level="end_of_step_before_constitutive_return",
    )
    result["cell_global"] = None
    if element_ids is not None and cell is not None and offsets is not None:
        if len(element_ids) != len(offsets) - 1:
            raise ValueError("validity global element IDs must match the material cell layout")
        number = int(element_ids[cell])
        if number < 0:
            raise ValueError("validity global element ID must be nonnegative")
        result["cell_global"] = number
        result["cell_global_scope"] = "zero_based_reference_cell_id_and_VTKHDF_cell_index"
    if not cell_minimum_only:
        result["point_values"] = {
            name: float(v) if math.isfinite(v) else None
            for name, v in [("J", J[point_index])]
            + ([] if S is None else [("sigma_min", S[point_index, -1])])
        }
    return result


@dataclass(frozen=True, slots=True)
class ValidityHistory:
    """First advisory-envelope crossings for accepted-prefix reporting.

    first_crossing_time holds the earliest crossing of any channel [s].
    first_crossing_times and crossing_locations retain each channel's first
    time and location. J is det(F), sigma is the minimum principal stretch,
    and eqp is equivalent plastic strain; all three are dimensionless.
    max_below_j_fraction is the largest sampled fraction of existing points
    below the configured J threshold, not a volume fraction or continuous
    maximum. The mutable containers participate in step rollback.
    """

    material: "ConstitutiveRuntime"
    kernels: "ConstitutiveKernels"
    first_crossing_time: list[float | None] = field(default_factory=lambda: [None])
    first_crossing_times: dict[str, float | None] = field(
        default_factory=lambda: {"J": None, "sigma": None, "eqp": None}
    )
    max_below_j_fraction: list[float] = field(default_factory=lambda: [0.0])
    crossing_locations: dict[str, dict[str, Any]] = field(default_factory=dict)
    element_ids: npt.NDArray[np.int64] | None = (
        None  # global reference-cell/VTKHDF IDs in local cell order
    )

    def _crossing_locations(
        self, points: "DeformationMetrics", channels: list[str], *, step: int, time: float
    ) -> dict[str, dict[str, Any]]:
        comm = self.material.comm
        rank = 0 if comm is None else comm.rank
        values = {"J": points.J_min[0], "sigma": points.sigma_min[0]}
        with ds.collective_phase(comm, "validity location preparation"):
            local = {
                ch: _minimum_location(self.material, points, ch, values[ch], rank, self.element_ids)
                for ch in channels
            }
        records = [local]
        if comm is not None and comm.size > 1:
            records = comm.allgather(local)
            ds.COMMUNICATION.mpi["allgather"] += 1
        locations = {}
        for ch in channels:
            candidates = [item for record in records if (item := record[ch]) is not None]
            location = (
                min(candidates, key=lambda item: item["rank"])
                if candidates
                else dict(
                    location_kind="unavailable", reason="minimum_not_located_in_cached_geometry"
                )
            )
            locations[ch] = dict(
                location,
                step=int(step),
                time=float(time),
                value=float(values[ch]),
                threshold=float(
                    getattr(
                        self.material.cfg.limits,
                        "validity_j_min" if ch == "J" else "validity_sigma_min",
                    )
                ),
            )
        return locations

    def observe_geometry(
        self,
        points: "DeformationMetrics",
        *,
        step: int,
        time: float,
        dt_step: float,
        monitor: TextIO,
        endpoint_time: float | None = None,
    ) -> None:
        endpoint_time = time + dt_step if endpoint_time is None else endpoint_time
        comm, limits = self.material.comm, self.material.cfg.limits
        crossings = (
            ("J", points.J_min[0] < limits.validity_j_min),
            ("sigma", points.sigma_min[0] < limits.validity_sigma_min),
        )
        first = [ch for ch, hit in crossings if hit and self.first_crossing_times[ch] is None]
        if first:
            locations = self._crossing_locations(points, first, step=step, time=endpoint_time)
            with ds.collective_phase(comm, "geometry validity publication"):
                if self.first_crossing_time[0] is None:
                    print(
                        f"[validity] model-validity boundary crossed at t={endpoint_time:.6e} s "
                        f"(J_gp_min={points.J_min[0]:.4f} < {limits.validity_j_min} or "
                        f"sigma_min={points.sigma_min[0]:.4f} < {limits.validity_sigma_min}) — "
                        "configured advisory envelope exceeded; assess material and "
                        "mesh sensitivity"
                    )
                    monitor.write(
                        f"# VALIDITY t={endpoint_time:.6e} step={step} "
                        f"J_gp_min={points.J_min[0]:.6e} sigma_min={points.sigma_min[0]:.6e}\n"
                    )
                for ch in first:
                    monitor.write(f"# VALIDITY_CH channel={ch} t={endpoint_time:.6e} step={step}\n")
                for ch, location in locations.items():
                    monitor.write(
                        "# VALIDITY_LOCATION "
                        + json.dumps(dict(channel=ch, **location), sort_keys=True, allow_nan=False)
                        + "\n"
                    )
                monitor.flush()
            if self.first_crossing_time[0] is None:
                self.first_crossing_time[0] = endpoint_time
            for ch in first:
                self.first_crossing_times[ch] = endpoint_time
            self.crossing_locations.update(locations)

        if step % FRACTION_SAMPLE_INTERVAL == 0:
            J = self.material.kinematics.J[0]
            if comm is None:
                if J is None:
                    return
                existing = self.material.gp.active_mask(self.material.cfg, self.material.cells)
                fraction = self.kernels.beyond_validity_fraction(existing, J, limits.validity_j_min)
            else:
                with ds.collective_phase(comm, "validity fraction preparation"):
                    counts = [0, 0]
                    if J is not None:
                        existing = self.material.gp.active_mask(
                            self.material.cfg, self.material.cells
                        )
                        counts = [
                            int(np.count_nonzero((J < limits.validity_j_min) & existing)),
                            int(np.count_nonzero(existing)),
                        ]
                affected, total = ds.reduce_sum(comm, counts)
                fraction = affected / total if total > 0 else 0.0
            self.max_below_j_fraction[0] = max(self.max_below_j_fraction[0], fraction)

    def observe_eqp(
        self,
        point_strain_limits: npt.NDArray[np.float64],
        *,
        step: int,
        time: float,
        dt_step: float,
        monitor: TextIO,
    ) -> None:
        """Observe EQP alone; a driver can reuse its phase MAX verdict."""
        hit = self.material.agreed(self.eqp_crossing(point_strain_limits))
        self.observe_eqp_hit(hit, step=step, time=time, dt_step=dt_step, monitor=monitor)

    def eqp_crossing(self, point_strain_limits: npt.NDArray[np.float64]) -> bool:
        """Return a local predicate needing agreement before publishing."""
        # EQP is checked after this step's return mapping. A declared
        # calibration limit is finite and produces a crossing time. An
        # undeclared range uses infinity only as a no-crossing sentinel.
        # The terminal channel coverage distinguishes checked limits from
        # bodies with no declared limit.
        _eqp_now = as_array(self.material.history.eqp.vec)
        hg_material = getattr(self.material, "hg_material", [None])[0]
        scan = getattr(getattr(self.material, "kernels", None), "eqp_crossing", None)
        if (
            hg_material is None
            and isinstance(_eqp_now, np.ndarray)
            and _eqp_now.size >= UNBOUNDED_STRAIN_MIN_POINTS
            and _unbounded_strain_limits(
                self.material, _eqp_now, point_strain_limits, native_path=scan is not None
            )
        ):
            # x > +inf is false even for NaN/+inf. This is not a
            # finite-state check: the constitutive verdict still inspects
            # those fields.
            return False
        if (
            scan is not None
            and hg_material is None
            and np.shape(point_strain_limits) == _eqp_now.shape
        ):
            # One native scan checks existing material points against their
            # limits. Comparisons match NumPy: NaN is not a strain-limit
            # crossing.
            mutable = self.material.cfg.active_cells_mutable
            return bool(
                scan(
                    _eqp_now,
                    point_strain_limits,
                    self.material.cells.array if mutable else None,
                    None if mutable else self.material.gp.all_active_mask,
                    self.material.gp.offsets,
                )
                >= 0
            )
        existing_points = self.material.gp.active_mask(self.material.cfg, self.material.cells)
        hit = bool(np.any(existing_points & (_eqp_now > point_strain_limits)))
        if hg_material is not None and not hit:
            # (material-hourglass) a promoted cell's eqp lives at its 8
            # points: any of them beyond its cell's limit
            hit = bool(hg_material.material_eqp_crossing(self.material, point_strain_limits))
        return hit

    def observe_eqp_hit(
        self,
        _eqp_hit: bool,
        *,
        step: int,
        time: float,
        dt_step: float,
        monitor: TextIO,
        endpoint_time: float | None = None,
    ) -> None:
        """Publish the first globally agreed EQP crossing."""
        if not _eqp_hit or self.first_crossing_times["eqp"] is not None:
            return
        endpoint_time = time + dt_step if endpoint_time is None else endpoint_time
        with ds.collective_phase(self.material.comm, "EQP validity publication"):
            monitor.write(f"# VALIDITY_CH channel=eqp t={endpoint_time:.6e} step={step}\n")
            if self.first_crossing_time[0] is None:
                print(
                    "[validity] equivalent plastic strain exceeded a body's strain "
                    f"limit at t={endpoint_time:.6e} s "
                    "(run_status model_validity.material_strain_limits)"
                )
        self.first_crossing_times["eqp"] = endpoint_time
        self.crossing_locations["eqp"] = dict(
            step=int(step),
            time=float(endpoint_time),
            location_kind="unavailable",
            reason="EQP verdict records a global crossing without its attaining point",
        )
        if self.first_crossing_time[0] is None:
            self.first_crossing_time[0] = endpoint_time


def _accepted_crossings(
    cfg: "Config", history: "ValidityHistory", *, steps: int, time: float
) -> "dict[str, _Crossing]":
    """Detach first crossings at a valid endpoint, by interval-start index.

    Crossing times must lie inside the accepted clock. Any known zero-based
    observation step must be below the completed-step count. Unknown
    indices and missing point locations remain unavailable rather than
    being inferred.
    """
    from copy import deepcopy

    crossings: dict[str, _Crossing] = {}
    for channel in ("J", "sigma", "eqp"):
        clock = history.first_crossing_times.get(channel)
        if clock is None or not math.isfinite(clock) or not 0.0 <= clock <= time:
            continue
        location = deepcopy(history.crossing_locations.get(channel))
        observed_step = None if location is None else location.get("step")
        if observed_step is not None and not 0 <= observed_step < steps:
            continue
        threshold = (
            cfg.limits.validity_j_min
            if channel == "J"
            else cfg.limits.validity_sigma_min
            if channel == "sigma"
            else None
        )
        crossings[channel] = dict(
            channel=channel,
            time=float(clock),
            step=observed_step,
            accepted_step=None if observed_step is None else int(observed_step) + 1,
            threshold=threshold,
            value=None if location is None else location.get("value"),
            location=location,
            criterion=(
                "configured_deformation_envelope"
                if channel != "eqp"
                else "material_strain_limit_with_recorded_provenance"
            ),
        )
    return crossings


def model_validity_report(
    cfg: "Config",
    history: "ValidityHistory | None",
    *,
    accepted_interval_end: tuple[int, float] | None = None,
    state_available: bool = True,
) -> "_ValidityReport":
    """Detach cached first crossings in the last accepted interval prefix.

    J and minimum-stretch thresholds are configured advisory limits, not
    inferred material calibration. Plastic-strain limits retain their card
    or hardening-cap provenance. This reader touches no live point arrays
    and performs no MPI or new point scans. A failed terminal attempt may
    already have written history, so events beyond the separately accepted
    clock are excluded. Observation steps use the interval's zero-based
    starting index.
    """
    end_step, time = _accepted_interval_end(accepted_interval_end)
    steps = None if end_step is None else int(end_step)
    channels: dict[str, _Crossing | None] = dict.fromkeys(("J", "sigma", "eqp"))
    checked = False
    sampled_fraction = None
    if history is not None and steps is not None and steps > 0 and time is not None:
        checked = True
        channels.update(_accepted_crossings(cfg, history, steps=steps, time=time))
        if state_available:
            sampled_fraction = float(history.max_below_j_fraction[0])
    crossings = [value for value in channels.values() if value is not None]
    first = min(crossings, key=lambda value: value["time"]) if crossings else None
    strain_limits: dict[str, dict[str, object]] = {}
    for body in ("plate", "bullet"):
        properties = getattr(cfg.properties, body)
        limit = float(properties.eqp_calib)
        strain_limits[body] = dict(
            limit=limit if math.isfinite(limit) else None,
            provenance=properties.eqp_calib_src,
            hardening_cap_proxy=properties.eqp_calib_src == "saturation-cap",
            limit_available=math.isfinite(limit),
            checked=bool(checked and math.isfinite(limit)),
        )
    with_limit = [body for body, value in strain_limits.items() if value["limit_available"]]
    without_limit = [body for body, value in strain_limits.items() if not value["limit_available"]]
    coverage: dict[str, dict[str, object]] = {
        channel: dict(checked=bool(checked), criterion="configured_deformation_envelope")
        for channel in ("J", "sigma")
    }
    coverage["eqp"] = dict(
        checked=bool(checked and with_limit),
        bodies_with_limit=with_limit,
        bodies_without_limit=without_limit,
        complete_limit_coverage=not without_limit,
        status=(
            "NOT_MEASURED"
            if not checked
            else "LIMIT_UNDECLARED"
            if not with_limit
            else "PARTIAL_LIMIT_COVERAGE"
            if without_limit
            else "AVAILABLE_LIMITS_CHECKED"
        ),
    )
    return dict(
        checked=bool(checked),
        crossed=bool(crossings) if checked else None,
        status=(
            "OUTSIDE_CONFIGURED_ENVELOPE"
            if crossings
            else "NO_CROSSING_OBSERVED"
            if checked
            else "NOT_MEASURED"
        ),
        first_crossing=first,
        channels=channels,
        channel_coverage=coverage,
        geometry_thresholds=dict(J=cfg.limits.validity_j_min, sigma=cfg.limits.validity_sigma_min),
        material_strain_limits=strain_limits,
        accepted_prefix=dict(steps=steps, time=time),
        live_state_available=bool(state_available),
        sampled_J_beyond_fraction_max=sampled_fraction,
        fraction_sampling_interval=FRACTION_SAMPLE_INTERVAL,
        step_indexing="zero_based_interval_start; accepted_step=step+1",
        scope="cached observations on accepted intervals; configured deformation thresholds "
        "and available material strain limits only",
    )
