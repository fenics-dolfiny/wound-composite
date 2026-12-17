"""Run an IMPPY explicit impact simulation from standard/advanced input."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from types import FrameType, ModuleType
from typing import TYPE_CHECKING, Any, NoReturn

from imppy.reporting import HistoryRow
from imppy.reporting.console import Console

if TYPE_CHECKING:
    from mpi4py.MPI import Intracomm

    from imppy.config import Config, ConfigInput
    from imppy.output import RunOutput
    from imppy.reporting.monitoring import SimulationMonitor
    from imppy.solver import ExplicitSolver

    _AcceptedClock = tuple[float, int, float | None]


class TerminationSignal(SystemExit):
    """SIGTERM before stepping; the loop has a coordinated-stop handler."""

    code: int

    def __init__(self, signum: int) -> None:
        super().__init__(128 + signum)
        self.signum = signum

    def __str__(self) -> str:
        return signal.Signals(self.signum).name + " received"


def _terminate(signum: int, frame: FrameType | None) -> NoReturn:
    # One shot: the abort record that follows must not be interrupted
    # again.
    signal.signal(signum, signal.SIG_IGN)
    raise TerminationSignal(signum)


class _CliProgress:
    """Root-only presentation of existing observations, phase wall clocks.

    No solver fields, interval decisions or MPI operations belong here.
    target is the physical end time in seconds; clock measures wall time.
    Observation timings overlap the enclosing setup/loop/finalization
    phase.
    """

    loop_start: float | None
    loop_end: float | None

    def __init__(
        self,
        started_at: float,
        target: float,
        *,
        hourglass: str = "off",
        clock: Callable[[], float] = perf_counter,
        console: Console | None = None,
    ) -> None:
        self.clock, self.started_at, self.target = clock, started_at, float(target)
        self.console = Console() if console is None else console
        self.loop_start = self.loop_end = None
        self.observation_seconds = self.loop_observation_seconds = 0.0
        self.h_contact: float | None = None
        self.hourglass = hourglass
        self.quality: dict[str, Any] = {
            "scope": "cadenced accepted observations, not every-increment maxima",
            "samples": 0,
        }
        self.penetration_warned = False

    def start_loop(self) -> None:
        self.loop_start = self.clock()

    def end_loop(self) -> float:
        if self.loop_end is None:
            self.loop_end = self.clock()
        return self.loop_end

    def observe(self, reports: RunOutput, *, replace_last: bool = False) -> HistoryRow:
        started = self.clock()
        from copy import deepcopy

        if replace_last:
            self.quality = deepcopy(self.previous_quality)
        self.previous_quality: dict[str, Any] = deepcopy(self.quality)
        try:
            return reports.observe(on_root=self.sample, replace_last=replace_last)
        finally:
            elapsed = self.clock() - started
            self.observation_seconds += elapsed
            if self.loop_start is not None and self.loop_end is None:
                self.loop_observation_seconds += elapsed

    def sample(self, row: Mapping[str, Any]) -> None:
        time = float(row["time"])
        step = int(row["step"])
        now = self.clock()
        elapsed = (
            0.0
            if self.loop_start is None
            else (now if self.loop_end is None else self.loop_end) - self.loop_start
        )
        eta = (
            elapsed * max(self.target - time, 0.0) / time
            if time > 0.0 and self.loop_start is not None
            else None
        )
        fraction = min(max(time / self.target, 0.0), 1.0)
        message = (
            f"[progress] step={step} t={time:.6e}/{self.target:.6e} s "
            f"({100 * fraction:.1f}%) loop={elapsed:.2f} s "
        )
        message += "ETA unavailable" if eta is None else f"ETA~{eta:.2f} s"
        self.quality["samples"] += 1
        message += self._sample_contact(row, time, step)
        message += self._sample_hourglass(row, time, step)
        self.console.write(message, flush=True)

    def _sample_contact(self, row: Mapping[str, Any], time: float, step: int) -> str:
        """Retain the sampled penetration maximum and warn once."""
        message = ""
        penetration = row.get("max_penetration")
        if penetration is not None and self.h_contact is not None:
            ratio = float(penetration) / self.h_contact
            if math.isfinite(ratio):
                record = self.quality.setdefault(
                    "contact",
                    dict(
                        max_sampled_penetration_ratio=0.0,
                        threshold=1.0 * (1.0 + 1e-8),
                        contact_length=self.h_contact,
                    ),
                )
                if ratio >= record["max_sampled_penetration_ratio"]:
                    record.update(
                        max_sampled_penetration_ratio=ratio,
                        accepted_time=time,
                        contact_sample_time=row.get("contact_sample_time"),
                        step=step,
                    )
                message += f" p/h={ratio:.3g}"
                if ratio > record["threshold"] and not self.penetration_warned:
                    self.console.write(
                        "[quality] CONTACT_PENETRATION_TARGET_EXCEEDED: "
                        f"sampled p/h={ratio:.6g}; accepted t={time:.6e} s, "
                        f"contact sample t={row.get('contact_sample_time')}. "
                        "The run continues; review the numerical assessment.",
                        flush=True,
                    )
                    self.penetration_warned = True
        return message

    def _sample_hourglass(self, row: Mapping[str, Any], time: float, step: int) -> str:
        """Describe material enhancement or the hourglass-work share."""
        message = ""
        if self.hourglass == "material":
            self.quality["hourglass"] = dict(
                mode="material",
                assessment="enhanced material strains contribute to internal work; a standalone "
                "hourglass-work ratio is not applicable",
            )
            message += " HG(material): internal-work enhancement"
        elif self.hourglass != "off":
            work = float(row["shares"]["algorithmic"]["hourglass"])
            internal = float(row["internal_work"])
            ratio = abs(work) / abs(internal) if internal != 0.0 else None
            if ratio is not None and not math.isfinite(ratio):
                ratio = None
            record = self.quality.setdefault(
                "hourglass",
                dict(
                    mode=self.hourglass,
                    max_sampled_abs_work_ratio=None,
                    assessment="advisory work contribution; no universal accuracy threshold",
                ),
            )
            record.update(
                signed_work=work,
                internal_work=internal,
                abs_work_ratio=ratio,
                accepted_time=time,
                step=step,
            )
            if ratio is not None:
                maximum = record["max_sampled_abs_work_ratio"]
                record["max_sampled_abs_work_ratio"] = (
                    ratio if maximum is None else max(maximum, ratio)
                )
                message += f" |HG work|/|internal work|={ratio:.3g} (advisory)"
        return message

    def finish(self, steps: int) -> dict[str, float | bool | str | None]:
        loop_end = self.end_loop()
        now = self.clock()
        start = self.loop_start if self.loop_start is not None else loop_end
        initialization = start - self.started_at
        loop = 0.0 if self.loop_start is None else loop_end - start
        return dict(
            initialization_seconds=initialization,
            loop_seconds=loop,
            finalization_seconds=now - loop_end,
            total_seconds=now - self.started_at,
            observation_seconds=self.observation_seconds,
            loop_observation_seconds=self.loop_observation_seconds,
            mean_loop_ms_per_accepted_increment=1000 * loop / steps if steps else None,
            initialization_completed=self.loop_start is not None,
            scope="rank-zero wall clock through terminal-status preparation; "
            "loop includes inline output and any failed attempt; observation time overlaps "
            "its phase and excludes deferred close/drain work in finalization; "
            "ETA uses elapsed loop per simulated time and is only an estimate",
        )


@contextmanager
def _root_stdout(comm: Intracomm | None) -> Iterator[Callable[[], None]]:
    """Make stdout CLI-owned; public solver/library calls keep their own.

    Both Python and native fd1 output belong to rank zero. Prepare through
    the existing startup I/O agreement, and restore every partly installed
    worker redirect on entry failure or on leaving the CLI. Yield a
    one-shot local restore action so the run can agree/report cleanup
    before publishing status. The fallback stays local for asynchronous
    failures. Stderr is local.
    """
    if comm is None or comm.size == 1:
        yield lambda: None
        return
    from imppy.output import collective_io

    previous, saved, sink, native_flush, native_stdout = sys.stdout, None, None, None, None
    restored = False

    def prepare() -> None:
        nonlocal saved, sink, native_flush, native_stdout
        if comm.rank == 0:
            return
        import ctypes

        # Drain native stdio before changing fd1 and before restoring it,
        # so a buffered native worker message cannot escape after the
        # scope.
        libc = ctypes.CDLL(None, use_errno=True)
        native_flush = libc.fflush
        native_flush.argtypes, native_flush.restype = [ctypes.c_void_p], ctypes.c_int
        native_stdout = ctypes.c_void_p.in_dll(libc, "stdout")
        previous.flush()
        if native_flush(native_stdout):
            raise OSError(ctypes.get_errno(), "native stdout flush failed")
        saved = os.dup(1)
        sink = open(os.devnull, "w")
        os.dup2(sink.fileno(), 1)
        sys.stdout = sink

    def restore() -> None:
        nonlocal restored
        if restored:
            return
        restored = True
        errors = []

        def attempt(action: Callable[[], object]) -> None:
            try:
                action()
            except BaseException as exc:
                errors.append(exc)

        def flush_native() -> None:
            if native_flush is not None and native_flush(native_stdout):
                raise OSError("native stdout restoration flush failed")

        if saved is not None or sink is not None:
            if sink is not None:
                attempt(sink.flush)
            attempt(flush_native)
            if saved is not None:
                attempt(lambda: os.dup2(saved, 1))
            sys.stdout = previous
            if saved is not None:
                attempt(lambda: os.close(saved))
            if sink is not None:
                attempt(sink.close)
        if errors:
            for exc in errors[1:]:
                errors[0].add_note(f"Additional stdout cleanup error: {type(exc).__name__}: {exc}")
            raise errors[0]

    failure = None
    try:
        collective_io(comm, "CLI stdout ownership", prepare)
        yield restore
    except BaseException as exc:
        failure = exc
        raise
    finally:
        try:
            restore()
        except BaseException as exc:
            if failure is None:
                raise
            failure.add_note(f"CLI stdout restoration failed: {type(exc).__name__}: {exc}")


def _parse_arguments(
    argv: Sequence[str] | None,
) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    """Parse and validate CLI options before numerical runtime imports."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="example (small plate/projectile, serial):\n"
        "  python -B -m imppy \\\n"
        "    --config demo/imppy/gmsh_dolfiny/plate_projectile.json \\\n"
        "    --advanced-config demo/imppy/gmsh_dolfiny/plate_projectile.advanced.json \\\n"
        "    --output path/to/new-result-directory\n\n"
        "Start a case from demo/imppy/config.template.json and "
        "demo/imppy/config.advanced.template.json.\n"
        "Guides: docs/imppy/running.md (serial and MPI runs),\n"
        "docs/imppy/configuration_reference.md (options and model paths),\n"
        "docs/imppy/output.md (run files, status and exit codes).",
    )
    parser.add_argument("--config", required=True, help="standard IMPPY JSON configuration")
    parser.add_argument(
        "--advanced-config",
        required=True,
        help="advanced IMPPY JSON file; a file containing {} adds no overrides",
    )
    parser.add_argument(
        "--mesh", help="tagged Gmsh .msh; otherwise generate the configured complete geometry"
    )
    parser.add_argument("--output", required=True, help="new result directory")
    parser.add_argument(
        "--bushing-loads",
        action="store_true",
        help="record assembly bushing loads and motion in bushing_loads.npz",
    )
    parser.add_argument(
        "--mesh-size",
        type=float,
        help="absolute far-field Gmsh target size [m]; local refinements remain active",
    )
    parser.add_argument(
        "--maximum-dt",
        type=float,
        help="optional timestep ceiling [s]; all numerical limits still apply",
    )
    parser.add_argument(
        "--fixed-boundary",
        default=None,
        help="boundary physical-group name or | union; omitted uses the configured support groups",
    )
    parser.add_argument(
        "--traceback", action="store_true", help="show Python tracebacks for configuration refusals"
    )
    parser.add_argument(
        "--wall-limit",
        type=float,
        help="wall-clock seconds from driver start (setup included) after which every rank "
        "stops at the next step "
        "boundary, records ABORTED_INTERRUPTED and closes its outputs (exit 124)",
    )
    args = parser.parse_args(argv)
    for name in ("mesh", "fixed_boundary"):
        if getattr(args, name) == "":
            parser.error(
                "--"
                + name.replace("_", "-")
                + " must not be empty; omit it to use the configured default"
            )
    if args.mesh is not None and args.mesh_size is not None:
        parser.error("--mesh-size applies only to generated meshes; omit it with --mesh")
    for name in ("mesh_size", "maximum_dt", "wall_limit"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0.0):
            parser.error("--" + name.replace("_", "-") + " must be finite and positive")
    return parser, args


def main(argv: Sequence[str] | None = None) -> int:
    """Resolve inputs, initialize MPI and run one coupled simulation.

    Prepare native process settings before numerical imports. The input
    pair is read once, then resolved and checked on every rank before mesh
    setup. CLI options, signal scopes and terminal status belong to this
    entry point.
    """
    started_at = perf_counter()
    _parser, args = _parse_arguments(argv)

    # The input snapshot is deliberately read before importing any
    # numerical runtime: OpenMP waiting policy must precede native/MPI
    # initialization.
    from imppy.config import ConfigInput
    from imppy.mpi.execution import prepare_native_runtime

    inputs, error, cause = None, None, None
    try:
        inputs = ConfigInput.load(args.config, advanced_json=args.advanced_config)
        prepare_native_runtime(inputs.parallel)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        # A local read or process-setting failure must not leave peers
        # entering MPI alone. Successful ranks still configure native
        # settings first.
        error = f"{type(exc).__name__}: {exc}"
        cause = exc
    import mpi4py

    mpi4py.rc.thread_level = "funneled"
    from mpi4py import MPI

    def reject_configuration(errors: Sequence[str | None], cause: Exception | None) -> int:
        detail = "; ".join(dict.fromkeys(item for item in errors if item))
        if args.traceback:
            raise RuntimeError("configuration rejected: " + detail) from cause
        if MPI.COMM_WORLD.rank == 0:
            print("configuration rejected: " + detail, file=sys.stderr)
        return 2

    errors = MPI.COMM_WORLD.allgather(error)
    if any(errors) or inputs is None:
        return reject_configuration(errors, cause)
    # Resolve ordinary input errors before importing FEM/output.
    # Material-card derivation may load NumPy; MPI admission still precedes
    # the FEM runtime.
    from imppy.config import build_config

    cfg, error, cause = None, None, None
    try:
        cfg = build_config(inputs=inputs, fem_backend="dolfiny")
        from imppy.config_layout import validate_execution, validate_output_destination

        validate_execution(cfg, MPI.COMM_WORLD.size)
        validate_output_destination(cfg, args.output)
        if args.bushing_loads and cfg.geometry.target != "assembly":
            raise ValueError("--bushing-loads requires an assembly target")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        error = f"{type(exc).__name__}: {exc}"
        cause = exc
    decisions = MPI.COMM_WORLD.allgather((error, args.bushing_loads))
    errors = [item[0] for item in decisions]
    if any(errors) or cfg is None:
        return reject_configuration(errors, cause)
    if len({item[1] for item in decisions}) != 1:
        return reject_configuration(["--bushing-loads must agree on every rank"], None)
    with _root_stdout(MPI.COMM_WORLD) as restore_stdout:
        return _run(args, inputs, MPI, cfg, started_at, restore_stdout=restore_stdout)


def _record_cleanup_failure(
    status: dict[str, Any],
    failure: BaseException | None,
    exc: BaseException,
    code: str,
    field: str,
) -> BaseException:
    """Record each cleanup error, keeping the first failure and status."""
    if failure is None:
        failure = exc
        status.update(status=code)
    status[field] = f"{type(exc).__name__}: {exc}"
    return failure


def _publish_json(target: Path, text: str) -> None:
    """Publish prepared JSON (root only); failure keeps the old record."""
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(text)
    temporary.replace(target)


def _write_run_status(output: Path, status: Mapping[str, object]) -> None:
    """Preserve nonfinite-value spelling before atomic publication."""
    from imppy.output import _json_values

    _publish_json(
        output / "run_status.json",
        json.dumps(_json_values(status), indent=2, allow_nan=False) + "\n",
    )


def _build_run_setup(
    args: argparse.Namespace,
    inputs: ConfigInput,
    cfg: Config,
    mesh_path: Path,
    fixed_boundary: str,
    versions: Mapping[str, str | None],
) -> dict[str, object]:
    """Build setup metadata without creating resources or publishing it."""
    from imppy.config import resolved_config_dict
    from imppy.reporting.output import projectile_fold_rule

    return dict(
        backend="gmsh-dolfiny",
        config=resolved_config_dict(cfg),
        configuration_files=list(inputs.files),
        mesh=str(mesh_path),
        command_line=dict(
            maximum_dt=args.maximum_dt,
            mesh_size=args.mesh_size,
            wall_limit=args.wall_limit,
            mesh_source="provided" if args.mesh is not None else "generated",
            fixed_boundary=fixed_boundary,
            **({"bushing_loads": True} if args.bushing_loads else {}),
        ),
        failure_handling="invalidate",
        versions=versions,
        impact_boundary=cfg.impact_boundary,
        clamped_boundaries=fixed_boundary,
        projectile_fold_rule=projectile_fold_rule(cfg),
        field_time_levels=dict(
            displacement="accepted endpoint",
            velocity_half="accepted staggered velocity",
            contact="last force evaluation; terminal refresh adds no second frame",
        ),
        projection_semantics=dict(
            measure="selected IRS reference quadrature, matched numerator/denominator lumped CG1",
            material_hourglass=(
                "eight committed points per controlled hexahedron, V0/8 weights; "
                "elastic modal field before promotion; unprojected point fields also in CellData"
                if cfg.regularization.hourglass_control == "material"
                else "not active"
            ),
        ),
        geometry_note="Untruncated hemispheres retain vertices and exterior geometry; annular "
        "wedges provide a conforming tetrahedral apex.",
    )


def _print_terminal_status(console: Console, status: Mapping[str, Any]) -> None:
    """Print final timing and status using the configured console mode."""
    from imppy.output import _json_values

    timing = status.get("timing")
    if timing is not None:
        console.write(
            "[timing] initialization={initialization_seconds:.3f} s "
            "loop={loop_seconds:.3f} s finalization={finalization_seconds:.3f} s "
            "total={total_seconds:.3f} s".format(**timing),
            flush=True,
        )
    console.write(json.dumps(_json_values(status), sort_keys=True, allow_nan=False), detail=True)


def _record_numerical_diagnostics(
    cfg: Config,
    solver: ExplicitSolver | None,
    status: dict[str, Any],
    accepted_clock: _AcceptedClock,
    comm: Intracomm,
    projectile_fold_rule: Callable[[Config, dict[str, int]], object],
) -> None:
    """Reduce committed-state checks while mesh communication is available.

    accepted_clock stores (physical time, accepted step count, last
    timestep). The reduction sums owned fold counts and takes maxima of
    diagnostic flags.
    """
    from imppy.mpi import distributed as ds

    available = bool(
        ds.reduce_min(
            comm,
            float(
                solver is not None
                and status.get("state_available", False)
                and solver.terminal_failure is None
            ),
        )
    )
    status["state_available"] = available
    if available and solver is not None:
        status["momentum"] = solver.momentum.finalize(solver.velocity.vec.NumPy(), committed=True)
        # Declarations are local owned-cell evaluations. Other removal
        # counters are already global and must not be summed.
        from dataclasses import asdict

        from imppy.reporting.output import (
            NUMERICAL_REASON_CODES,
            contact_consistency_report,
            numerical_reasons,
            removal_account,
        )

        with ds.collective_phase(comm, "terminal numerical diagnostics preparation"):
            erosion = dict(solver.transactions.state.erosion)
            diagnostics: dict[str, Any] = dict(
                operator=dict(solver.stability.state.stats),
                dc=dict(solver.distortion.dc.stats, floor_events=solver.distortion.dc.n_floor[0]),
                corner_force={}
                if solver.distortion.corner_force is None
                else dict(solver.distortion.corner_force.stats),
                energy_transfers=asdict(solver.material.runtime.energy_transfers),
                contact_geometry=dict(solver.contact.runtime.accounting.contact_geom_stats),
                contact_quality=dict(solver.contact.runtime.accounting.contact_quality_stats),
                contact_damping=dict(solver.contact.runtime.state.damp_stats),
                contact_integrity=contact_consistency_report(solver.contact.runtime.accounting),
                kin=dict(solver.rigid_constraint_state.kin),
                rigid=dict(
                    solver.rigid_constraint_state.pose,
                    dissipation=solver.rigid_constraint_state.dissipation,
                ),
                underintegrated_cells_present=cfg.model.irs_order == 0
                and any(
                    len(batch.cells) > 0 and batch.cell_type != "tetrahedron"
                    for batch in solver.mesh.batches
                ),
            )
            local_reasons = numerical_reasons(
                cfg,
                diagnostics,
                initial_energy=solver.initial_energy,
            )
            diagnostic_reduction = ds.MixedReduction(comm, 3, len(NUMERICAL_REASON_CODES) + 5)
            fold_count_names = (
                "n_bullet_fold_declared",
                "n_bullet_fold_unproved",
                "n_bullet_certificate_unresolved",
            )
            local_counts = [int(erosion.get(key, 0)) for key in fold_count_names]
            if any(count < 0 or count > 2**53 // comm.size for count in local_counts):
                raise OverflowError("terminal fold counters exceed the exact reduction range")
            diagnostic_reduction.sums[:] = local_counts
            quality = [
                float(diagnostics["contact_quality"].get(key, 0.0))
                for key in ("pen_ratio_max", "accepted_ratio_max")
            ]
            quality_invalid = not all(math.isfinite(value) and value >= 0.0 for value in quality)
            diagnostic_reduction.maxima[:] = [
                float(code in local_reasons) for code in NUMERICAL_REASON_CODES
            ] + [
                float(diagnostics["underintegrated_cells_present"]),
                *(quality if not quality_invalid else [0.0, 0.0]),
                float(quality_invalid),
                float(diagnostics["contact_integrity"]["invalid_candidates"] > 0),
            ]
        fold_counts, global_flags = ds.reduce_mixed(diagnostic_reduction)
        with ds.collective_phase(comm, "terminal numerical diagnostics publication"):
            if any(count > 2**53 for count in fold_counts):
                raise OverflowError("global fold counters exceed the exact reduction range")
            reason_flags = global_flags[: len(NUMERICAL_REASON_CODES)]
            (
                underintegrated,
                penetration_ratio,
                onset_ratio,
                invalid_quality,
                rejected_candidates,
            ) = global_flags[len(NUMERICAL_REASON_CODES) :]
            status["numerical_reasons"] = [
                code for code, flag in zip(NUMERICAL_REASON_CODES, reason_flags) if flag
            ]
            status["stability_operator"] = diagnostics["operator"]
            status["underintegrated_cells_present"] = bool(underintegrated)
            measured = not bool(invalid_quality) and accepted_clock[1] > 0
            status["contact_quality"] = dict(
                checked=measured,
                penetration_ratio_max=float(penetration_ratio) if measured else None,
                onset_ratio_max=float(onset_ratio) if measured else None,
                penetration_limit=1.0,
                onset_limit=cfg.contact.pen_target_fraction,
                candidates_rejected=bool(rejected_candidates),
                scope="global depth/h_contact maxima and invalid-candidate presence; no "
                "attaining pair or time retained",
            )
            status["removal_rules"]["projectile_fold_rule"] = projectile_fold_rule(
                cfg, dict(zip(fold_count_names, map(int, fold_counts)))
            )
            status["removal"] = removal_account(
                erosion,
                solver.material.runtime.trial.damage_stats["n_deleted"],
            )
    else:
        status["momentum"] = dict(
            checked=False, passed=None, excluded="uncommitted_or_unavailable_state"
        )
        status["stability_operator"] = None
        status["contact_quality"] = dict(
            checked=False,
            penetration_ratio_max=None,
            onset_ratio_max=None,
            excluded="uncommitted_or_unavailable_state",
        )


def _record_run_assessments(
    cfg: Config,
    solver: ExplicitSolver | None,
    status: dict[str, Any],
    accepted_clock: _AcceptedClock,
    simulation_monitor: SimulationMonitor | None,
) -> None:
    """Add terminal validity, timestep and energy assessments to status.

    Assessment helpers take (step, physical time), reordered from the
    driver's accepted_clock tuple (physical time, step, last timestep).
    """
    from imppy.reporting.validity import model_validity_report

    status["model_validity"] = model_validity_report(
        cfg,
        None if solver is None else solver.validity,
        accepted_interval_end=(accepted_clock[1], accepted_clock[0]),
        state_available=bool(status.get("state_available", False)),
    )
    if solver is not None:
        from imppy.reporting.output import (
            accepted_contact_timestep_report,
            complete_cli_assessment,
            energy_assessment,
            timestep_assessment,
            timestep_recovery_report,
        )

        available = bool(status.get("state_available", False))
        accepted_end = (accepted_clock[1], accepted_clock[0])
        status["accepted_contact_step"] = accepted_contact_timestep_report(
            cfg,
            solver.stability.state.stats,
            state_available=available,
            accepted_interval_end=accepted_end,
        )
        reasons, flags = timestep_assessment(
            cfg,
            solver.stability.state.stats,
            state_available=available,
            accepted_interval_end=accepted_end,
        )
        status["timestep_reasons"] = reasons
        status["reporting_flags"] = flags
        status["step_growth"] = timestep_recovery_report(
            solver.stability, state_available=available
        )
        status["energy"] = energy_assessment(
            cfg,
            solver.initial_energy,
            None if simulation_monitor is None else simulation_monitor.energy_samples,
            solver.work,
            state_available=available,
            accepted_interval_end=accepted_end,
        )
        complete_cli_assessment(cfg, status)


def _record_run_failure(
    solver: ExplicitSolver | None,
    status: dict[str, object],
    accepted_clock: _AcceptedClock,
    exc: BaseException,
    *,
    interrupted: bool,
) -> None:
    """Keep the accepted clock on trial failure or interruption."""
    if interrupted and solver is not None and solver.terminal_failure is None:
        # An asynchronous exception can bypass advance()'s
        # Exception-only rollback boundary. Its current arrays must
        # never be published.
        prior = (accepted_clock[0], accepted_clock[1], accepted_clock[2] or 0.0)
        solver._invalidate_terminal("interruption", prior)
    status.update(
        status="ABORTED_INTERRUPTED" if interrupted else "ABORTED_ERROR",
        error=f"{type(exc).__name__}: {exc}",
        time=accepted_clock[0],
        accepted_time=accepted_clock[0],
        accepted_steps=accepted_clock[1],
        accepted_dt=accepted_clock[2],
        failure_handling="invalidate",
        state_committed=solver is not None,
        state_available=solver is not None,
    )
    terminal_failure = None if solver is None else solver.terminal_failure
    if terminal_failure is not None:
        # The failed trial may contain NaNs and even a partly
        # published clock. Read only scalar metadata retained
        # before that attempt.
        status.update(
            terminal_failure=terminal_failure,
            state_committed=False,
            state_available=False,
            time=terminal_failure["accepted_time"],
            accepted_time=terminal_failure["accepted_time"],
            accepted_steps=terminal_failure["accepted_step"],
            accepted_dt=terminal_failure["accepted_dt"],
            attempted_time=terminal_failure["attempted_time"],
            attempted_step=terminal_failure["attempted_step"],
            uncommitted_tail_outputs_suppressed=["plastic_cells", "contact_record"],
        )


def _run(
    args: argparse.Namespace,
    inputs: ConfigInput,
    MPI: ModuleType,
    cfg: Config,
    started_at: float,
    *,
    restore_stdout: Callable[[], None] | None = None,
) -> int:
    """Coordinate setup, accepted increments, numerical reports, cleanup.

    run_setup describes configuration and mesh metadata. accepted_clock
    keeps the last accepted (time, step, timestep), including after a
    failed trial. gc_started tracks collector cleanup; the first failure
    sets the run status.
    """
    from importlib.metadata import PackageNotFoundError, version

    import basix
    import dolfinx
    import gmsh

    from imppy.mpi import distributed as ds
    from imppy.mpi.execution import (
        _admit_serial_allocation,
        cpu_allocation_error,
        process_cpu_slots,
        validate_mpi_resources,
    )

    try:
        dolfiny_version = version("dolfiny")
    except PackageNotFoundError:
        if dolfinx.has_petsc:
            raise
        dolfiny_version = None
    from imppy.geometry.generate import generate_impact_mesh
    from imppy.geometry.mesh import GmshMesh
    from imppy.output import RunOutput, archive_inputs, collective_io
    from imppy.regncontrol.gc_policy import GcPolicy
    from imppy.reporting import event_timers
    from imppy.reporting.monitoring import SimulationMonitor
    from imppy.reporting.output import projectile_fold_rule, reached_target_time
    from imppy.solver import ExplicitSolver, StopRequested, check_capabilities

    comm = MPI.COMM_WORLD
    console = Console(cfg.output.console)
    progress = _CliProgress(
        started_at, cfg.time.t_end, hourglass=cfg.regularization.hourglass_control, console=console
    )
    collective_io(comm, "configuration admission", lambda: check_capabilities(cfg, ranks=comm.size))
    if comm.size > 1:
        validate_mpi_resources(
            comm,
            cfg.output.threads,
            cfg.parallel.contact_reply_threads,
            cfg.parallel.contact_core_lending,
        )
    else:
        _admit_serial_allocation()
        error = cpu_allocation_error([process_cpu_slots()], cfg.output.threads)
        if error:
            raise RuntimeError(error)
    thread_limit = None

    def configure_thread_limits() -> None:
        nonlocal thread_limit
        from threadpoolctl import threadpool_limits

        # Local dense algebra uses small matrices. Its BLAS pool must not
        # inherit the OpenMP budget intended for element/contact kernels.
        thread_limit = threadpool_limits(limits={"blas": 1, "openmp": cfg.output.threads})

    output = Path(args.output).resolve()
    collective_io(
        comm,
        "output directory creation",
        lambda: output.mkdir(parents=True, exist_ok=False),
        root_only=True,
    )
    mesh_path = Path(args.mesh).resolve() if args.mesh is not None else output / "mesh.msh"
    fixed_boundary = cfg.clamped_boundaries if args.fixed_boundary is None else args.fixed_boundary
    run_setup = _build_run_setup(
        args,
        inputs,
        cfg,
        mesh_path,
        fixed_boundary,
        dict(
            python=sys.version,
            dolfinx=dolfinx.__version__,
            dolfiny=dolfiny_version,
            basix=basix.__version__,
            gmsh=gmsh.__version__,
        ),
    )
    status: dict[str, Any] = dict(
        status="INITIALIZING",
        backend="gmsh-dolfiny",
        removal_rules=dict(projectile_fold_rule=projectile_fold_rule(cfg)),
    )
    collective_io(
        comm,
        "startup status publication",
        lambda: _write_run_status(output, status),
        root_only=True,
    )
    solver = reports = mesh = monitor_stream = simulation_monitor = None
    bushing_loads = None
    gc_policy = GcPolicy.from_config(cfg.runtime)
    event_timer_buffer = None
    event_timers.install(None)
    failure: BaseException | None = None
    gc_started = False
    interruption = None
    accepted_clock: _AcceptedClock = (0.0, 0, None)
    sigterm = None  # (previous handler,) while this run owns SIGTERM
    try:
        try:
            try:
                sigterm = (signal.signal(signal.SIGTERM, _terminate),)
            except ValueError:
                pass  # not the main thread: signals stay with the caller
            collective_io(
                comm,
                "run input archive",
                lambda: archive_inputs(cfg, output, run_setup),
                root_only=True,
            )
            collective_io(comm, "native thread limits", configure_thread_limits)
            if args.mesh is None:
                collective_io(
                    comm,
                    "configured Gmsh generation",
                    lambda: generate_impact_mesh(cfg, mesh_path, size=args.mesh_size),
                    root_only=True,
                )
            mesh = GmshMesh.read(mesh_path, comm, cfg=cfg)
            run_setup["mesh_partition"] = mesh.partition_info
            run_setup["material_regions"] = {
                str(tag): name
                for name, (dimension, tag) in mesh.physical_groups.items()
                if dimension == 3 and name in cfg.body_by_material
            }
            monitor_stream = collective_io(
                comm,
                "monitor stream initialization",
                lambda: SimulationMonitor.open_stream(cfg, output, comm.rank),
            )
            solver = ExplicitSolver(
                cfg,
                mesh,
                fixed_boundary=fixed_boundary,
                maximum_dt=args.maximum_dt,
                output_directory=output,
                monitor=monitor_stream,
                failure_handling="invalidate",
            )
            # Material layouts contain owned cells only; rank zero is empty
            # in MPI.
            local_points = collective_io(
                comm,
                "material point counts",
                lambda: tuple(
                    int((solver.material.layout.mat_idx == body).sum()) for body in (0, 1)
                ),
            )
            point_counts = comm.gather(local_points, root=0)

            def report_material_points() -> None:
                plate = sum(counts[0] for counts in point_counts)
                projectile = sum(counts[1] for counts in point_counts)
                console.write(
                    f"[material] Integration points (global): {plate + projectile:,} total; "
                    f"{plate:,} plate; {projectile:,} projectile"
                )

            collective_io(comm, "material point summary", report_material_points, root_only=True)
            progress.h_contact = solver.contact.runtime.setup.h_contact
            accepted_clock = (float(solver.time), int(solver.step), float(solver.previous_dt))
            simulation_monitor = SimulationMonitor(cfg, solver, output, stream=monitor_stream)
            monitor_stream = None  # SimulationMonitor owns the stream after initialization.
            run_setup["probes"] = dict(
                u3_reference=dict(
                    position=[cfg.geometry.probe_x0, cfg.geometry.probe_y0, 0.0],
                    sampled_material=simulation_monitor.point.material,
                    sampling="exact-reference-point physical CG1 interpolation",
                ),
                peeq_reference_volume=simulation_monitor.peeq.volume,
                peeq_material="plate",
                peeq_activity_weighted=False,
            )
            collective_io(
                comm,
                "resolved run setup",
                lambda: _publish_json(
                    output / "run_setup.json",
                    json.dumps(run_setup, indent=2, allow_nan=False) + "\n",
                ),
                root_only=True,
            )
            event_timer_buffer = (
                collective_io(
                    comm,
                    "event timer allocation",
                    lambda: event_timers.EventTimers(cfg.output.event_timers, rank=comm.rank),
                )
                if cfg.output.event_timers
                else None
            )
            reports = RunOutput(
                cfg, solver, output, event_timers=event_timer_buffer, monitor=simulation_monitor
            )
            if args.bushing_loads:
                from imppy.coupling import FILE_NAME, BushingLoads

                bushing_loads = BushingLoads(solver)
            progress.observe(reports)
            observed = solver.step
            event_timers.install(event_timer_buffer)
            gc_started = True
            collective_io(comm, "garbage collector setup", gc_policy.start)
            collection_interval = gc_policy.refreeze_steps
            progress.start_loop()
            if sigterm is not None:
                # During time stepping every rank stops at the next agreed
                # step boundary.
                def request_stop(signum: int, frame: FrameType | None) -> None:
                    solver.stop_request[0] = max(solver.stop_request[0], 1.0)

                signal.signal(signal.SIGTERM, request_stop)
            while not reached_target_time(solver.time, cfg.time.t_end):
                if args.wall_limit is not None and perf_counter() - started_at >= args.wall_limit:
                    solver.stop_request[0] = max(solver.stop_request[0], 2.0)
                try:
                    solver.advance(cfg.time.t_end)
                except StopRequested as stop:
                    interruption = stop
                    break
                accepted_clock = (float(solver.time), int(solver.step), float(solver.previous_dt))
                if bushing_loads is not None:
                    bushing_loads.record()
                reports.step()
                if (
                    collection_interval is not None
                    and solver.step > 0
                    and solver.step % collection_interval == 0
                ):
                    collective_io(
                        comm, "periodic garbage collection", lambda: gc_policy.step(solver.step)
                    )
                else:
                    gc_policy.step(solver.step)
                if (solver.step - 1) % cfg.output.mon_every == 0 and not reached_target_time(
                    solver.time, cfg.time.t_end
                ):
                    progress.observe(reports)
                    observed = solver.step
            progress.end_loop()
            collective_io(comm, "post-loop garbage collector restoration", gc_policy.end)
            gc_started = False
            solver.finish()
            # Closure changes contact fields and deferred work even when
            # this step was already sampled. Replace that observation,
            # including its frame.
            progress.observe(
                reports, replace_last=interruption is not None and observed == solver.step
            )
            status.update(
                status="COMPLETED",
                time=solver.time,
                steps=solver.step,
                state_committed=True,
                state_available=True,
                failure_handling="invalidate",
                elements=mesh.global_cell_count,
                vertices=mesh.global_vertices,
                visualization=str(output / "impact.vtkhdf") if cfg.output.vtk else None,
            )
            if interruption is None:
                status.update(numerical_execution="completed on physical Gmsh degrees of freedom")
            else:
                status.update(
                    status="ABORTED_INTERRUPTED",
                    error=f"{type(interruption).__name__}: {interruption}",
                    accepted_time=solver.time,
                    accepted_steps=solver.step,
                    accepted_dt=solver.previous_dt,
                )
        except (Exception, KeyboardInterrupt, SystemExit) as exc:
            # Preserve the first failure while preparing its terminal
            # record, including before the coordinated stepping handler was
            # installed.
            if sigterm is not None:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
            interrupted = isinstance(exc, (KeyboardInterrupt, SystemExit))
            if interrupted and comm.size > 1:
                # A signal may interrupt only one rank, even inside a
                # native call. Do not enter unmatched cleanup collectives;
                # retain the startup marker and terminate the communicator.
                # Abort must not return.
                code = (
                    130
                    if isinstance(exc, KeyboardInterrupt)
                    else exc.code
                    if isinstance(exc, TerminationSignal)
                    else 2
                )
                try:
                    comm.Abort(code)
                finally:
                    os._exit(code)
            failure = SystemExit(2) if isinstance(exc, SystemExit) and not exc.code else exc
            _record_run_failure(solver, status, accepted_clock, exc, interrupted=interrupted)
        finally:
            # Finish the terminal record; SIGKILL still ends it.
            if sigterm is not None:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
            progress.end_loop()
            try:
                collective_io(
                    comm,
                    "garbage collector cleanup",
                    lambda: gc_policy.end() if gc_started else None,
                )
            except Exception as exc:
                failure = _record_cleanup_failure(
                    status, failure, exc, "ABORTED_CLEANUP", "gc_cleanup_error"
                )
            event_timers.install(None)
            if reports is not None:
                try:
                    reports.close(accepted_state=reports.solver.terminal_failure is None)
                except Exception as exc:
                    failure = _record_cleanup_failure(
                        status, failure, exc, "ABORTED_OUTPUT", "output_error"
                    )
            elif simulation_monitor is not None:
                try:
                    simulation_monitor.close()
                except Exception as exc:
                    failure = _record_cleanup_failure(
                        status, failure, exc, "ABORTED_OUTPUT", "output_error"
                    )
            if monitor_stream is not None:
                try:
                    collective_io(comm, "monitor stream cleanup", monitor_stream.close)
                except Exception as exc:
                    failure = _record_cleanup_failure(
                        status, failure, exc, "ABORTED_OUTPUT", "output_error"
                    )
            # Momentum belongs to the accepted staggered state. Reduce it
            # once, while its physical mesh/communicator is still alive. A
            # failed terminal trial must not read its potentially poisoned
            # arrays.
            try:
                _record_numerical_diagnostics(
                    cfg, solver, status, accepted_clock, comm, projectile_fold_rule
                )
            except Exception as exc:
                failure = _record_cleanup_failure(
                    status, failure, exc, "ABORTED_OUTPUT", "momentum_error"
                )
            try:
                # Communicator release may fail inside MPI: a trailing
                # local error agreement cannot safely recover an unmatched
                # Free().
                with ds.opaque_collective(comm, "mesh cleanup"):
                    present = comm.allgather(mesh is not None)
                    if any(present) and not all(present):
                        raise RuntimeError("mesh ownership differs across ranks during cleanup")
                    if mesh is not None:
                        mesh.close()
            except Exception as exc:
                failure = _record_cleanup_failure(
                    status, failure, exc, "ABORTED_CLEANUP", "cleanup_error"
                )
            try:
                collective_io(
                    comm,
                    "native thread limits restoration",
                    lambda: (
                        thread_limit.restore_original_limits() if thread_limit is not None else None
                    ),
                )
            except Exception as exc:
                failure = _record_cleanup_failure(
                    status, failure, exc, "ABORTED_CLEANUP", "blas_cleanup_error"
                )
            try:
                collective_io(
                    comm,
                    "CLI stdout restoration",
                    lambda: restore_stdout() if restore_stdout is not None else None,
                )
            except Exception as exc:
                failure = _record_cleanup_failure(
                    status, failure, exc, "ABORTED_CLEANUP", "stdout_cleanup_error"
                )

            def prepare_terminal_status() -> None:
                _record_run_assessments(cfg, solver, status, accepted_clock, simulation_monitor)
                if comm.rank == 0:
                    status["timing"] = progress.finish(accepted_clock[1])
                    status["sampled_quality"] = progress.quality

            try:
                collective_io(comm, "terminal status preparation", prepare_terminal_status)
            except Exception as exc:
                failure = _record_cleanup_failure(
                    status, failure, exc, "ABORTED_OUTPUT", "status_preparation_error"
                )
            if bushing_loads is not None:
                # The recorder owns the accepted prefix even if a later
                # trial or another output failed. Publish it only once.
                outcome = "completed"
                if status["status"] == "ABORTED_INTERRUPTED":
                    outcome = "interrupted"
                elif failure is not None:
                    outcome = "aborted"
                try:
                    bushing_loads.write(
                        output / FILE_NAME,
                        {"status": outcome, "accepted_steps": accepted_clock[1]},
                    )
                except Exception as exc:
                    failure = _record_cleanup_failure(
                        status, failure, exc, "ABORTED_OUTPUT", "bushing_loads_error"
                    )
            try:
                collective_io(
                    comm,
                    "terminal status publication",
                    lambda: _write_run_status(output, status),
                    root_only=True,
                )
            except Exception as exc:
                failure = _record_cleanup_failure(
                    status, failure, exc, "ABORTED_OUTPUT", "status_publication_error"
                )
        try:
            collective_io(
                comm,
                "terminal console output",
                lambda: _print_terminal_status(console, status),
                root_only=True,
            )
        except Exception as exc:
            failure = _record_cleanup_failure(
                status, failure, exc, "ABORTED_OUTPUT", "console_error"
            )
            try:
                collective_io(
                    comm,
                    "status after console failure",
                    lambda: _write_run_status(output, status),
                    root_only=True,
                )
            except Exception as publication_error:
                failure = _record_cleanup_failure(
                    status, failure, publication_error, "ABORTED_OUTPUT", "status_publication_error"
                )
        if failure is not None:
            raise failure
        if interruption is not None:
            raise SystemExit(interruption.exit_code)
        return 0
    finally:
        if sigterm is not None:
            signal.signal(signal.SIGTERM, signal.SIG_DFL if sigterm[0] is None else sigterm[0])
