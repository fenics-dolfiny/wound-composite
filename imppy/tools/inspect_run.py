#!/usr/bin/env python3
"""Summarize a CLI run's status; optionally plot its accepted history."""

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from typing import Literal, Required, TypedDict

    class _RunStatus(TypedDict, total=False):
        status: Required[str]
        time: object
        accepted_time: object
        steps: object
        accepted_steps: object
        timing: dict[str, object] | None
        energy: dict[str, object] | None
        momentum: dict[str, object] | None
        model_validity: dict[str, object] | None
        sampled_quality: object
        removal: object
        stability_reasons: list[str] | None
        reporting_flags: list[str] | None
        consistency_limitations: list[str] | None
        model_scope: list[str] | None


_HISTORY_COLUMNS = (
    "time",
    "kinetic_energy_half_step",
    "strain_energy",
    "stored_contact_energy",
    "max_penetration",
    "active_pair_count",
    "work_split_residual",
    "contact_sample_time",
)


def _json_object(text: str, context: str) -> dict[str, Any]:
    """Reject non-object JSON with the file or history-line context."""
    try:
        value = json.loads(text)
    except ValueError as error:
        raise ValueError(f"{context}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{context}: expected a JSON object")
    return value


def _read_status(path: Path) -> "_RunStatus":
    status = _json_object(path.read_text(), path.name)
    if not isinstance(status.get("status"), str):
        raise ValueError(f"{path.name}: status must be a string")
    for key in ("timing", "energy", "momentum", "model_validity"):
        value = status.get(key)
        if value is not None and not isinstance(value, dict):
            raise ValueError(f"{path.name}: {key} must be an object or null")
    for key in ("stability_reasons", "reporting_flags", "consistency_limitations", "model_scope"):
        value = status.get(key)
        if value is not None and (
            not isinstance(value, list) or any(not isinstance(item, str) for item in value)
        ):
            raise ValueError(f"{path.name}: {key} must be an array of strings or null")
    # Only the keys validated above are used as nested objects or lists.
    return cast("_RunStatus", status)


def _history_row(text: str, context: str) -> dict[str, float | None]:
    row = _json_object(text, context)
    if row.get("time") is None:
        raise ValueError(f"{context}: time is required")
    for key in _HISTORY_COLUMNS:
        value = row.get(key)
        # The history writer encodes nonfinite observations as JSON
        # strings. Retain their meaning for summaries and Matplotlib's gap
        # handling; accepted simulation time itself must remain finite.
        if key != "time" and isinstance(value, str) and value in ("nan", "inf", "-inf"):
            row[key] = float(value)
            continue
        if value is not None:
            try:
                finite = type(value) in (int, float) and math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(f"{context}: {key} must be a finite number or null")
    return row


def _print_status(status: "_RunStatus", directory: Path) -> None:
    """Present the run's recorded assessments without reclassifying it."""
    print("Status:", status["status"])
    print("Accepted time [s]:", status.get("time", status.get("accepted_time", "unavailable")))
    print("Accepted steps:", status.get("steps", status.get("accepted_steps", "unavailable")))
    timing = status.get("timing") or {}
    if timing:
        print(
            "Wall time initialization / loop / finalization [s]:",
            timing.get("initialization_seconds"),
            "/",
            timing.get("loop_seconds"),
            "/",
            timing.get("finalization_seconds"),
        )
        print(
            "Mean loop time [ms/accepted increment]:",
            timing.get("mean_loop_ms_per_accepted_increment"),
        )
    if status.get("sampled_quality"):
        print("Sampled quality:", json.dumps(status["sampled_quality"], sort_keys=True))
    account_key: Literal["energy", "momentum"]
    for account_key in ("energy", "momentum"):
        account = status.get(account_key) or {}
        print(account_key.capitalize() + " account:", account.get("passed", "not measured"))
    validity = status.get("model_validity") or {}
    print("Advisory validity crossing:", validity.get("crossed", "not measured"))
    if status.get("removal"):
        print("Removal:", json.dumps(status["removal"], sort_keys=True))
    key: Literal["stability_reasons", "reporting_flags", "consistency_limitations", "model_scope"]
    for key in ("stability_reasons", "reporting_flags", "consistency_limitations", "model_scope"):
        values = status.get(key)
        print(
            key + ":",
            "not available"
            if values is None
            else ", ".join(map(str, values))
            if values
            else "none recorded",
        )
    print("Full assessment:", directory / "run_status.json")


def _read_history(
    path: Path, *, collect: bool
) -> tuple[dict[str, float | None] | None, list[dict[str, float | None]]]:
    """Read the last observation; retain plot columns only if requested."""
    rows, last_line, last_number = [], None, None
    last = None
    if path.exists():
        with path.open() as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                last_line, last_number = line, line_number
                if collect:
                    last = _history_row(line, f"{path.name} line {line_number}")
                    rows.append({key: last.get(key) for key in _HISTORY_COLUMNS})
    if last_line is not None and not collect:
        last = _history_row(last_line, f"{path.name} line {last_number}")
    return last, rows


def _print_observation(last: dict[str, float | None]) -> None:
    """Print the last saved row, which can precede the accepted state."""
    print("Last saved observation [s]:", last["time"])
    print(
        "Stored internal / staggered kinetic energy [J]:",
        last.get("strain_energy"),
        "/",
        last.get("kinetic_energy_half_step"),
    )
    print(
        "Contact sample time [s] / storage [J]:",
        last.get("contact_sample_time"),
        "/",
        last.get("stored_contact_energy"),
    )
    print(
        "Penetration [m] / active pairs:",
        last.get("max_penetration"),
        "/",
        last.get("active_pair_count"),
    )


def _plot_history(
    rows: list[dict[str, float | None]], stem: Path, *, tex: bool, no_tex: bool
) -> None:
    """Save the four-panel PDF/PNG view, importing Matplotlib lazily."""
    import matplotlib.pyplot as plt

    if not rows:
        raise ValueError("history.jsonl has no observations")
    latex = not no_tex and shutil.which("latex") is not None
    if tex and not latex:
        raise ValueError("--tex requires a LaTeX installation")
    with plt.rc_context({"font.family": "serif", "text.usetex": latex, "axes.grid": True}):
        fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.0), constrained_layout=True)
        try:

            def series(key: str, scale: float = 1.0) -> list[float]:
                return [
                    value * scale if (value := row.get(key)) is not None else float("nan")
                    for row in rows
                ]

            # _history_row requires a finite accepted time. Contact samples
            # and diagnostic values may be absent.
            times = series("time", 1e6)
            contact_times = series("contact_sample_time", 1e6)
            for key, label in (
                ("kinetic_energy_half_step", "Kinetic (staggered)"),
                ("strain_energy", "Internal"),
                ("stored_contact_energy", "Contact spring"),
            ):
                axes[0, 0].plot(
                    contact_times if key == "stored_contact_energy" else times,
                    series(key),
                    label=label,
                    linewidth=1.2,
                )
            axes[0, 0].set_ylabel("Energy [J]")
            axes[0, 0].legend(fontsize="small")
            axes[0, 1].plot(contact_times, series("max_penetration", 1e6))
            axes[0, 1].set_ylabel(r"Penetration [$\mu$m]")
            axes[1, 0].plot(contact_times, series("active_pair_count"))
            axes[1, 0].set_ylabel("Active pairs")
            axes[1, 1].plot(times, series("work_split_residual"))
            axes[1, 1].set_ylabel("Work split residual [J]")
            for axis in axes.flat:
                axis.set_xlabel(r"Time [$\mu$s]")
            axes[0, 1].set_xlabel(r"Contact sample time [$\mu$s]")
            axes[1, 0].set_xlabel(r"Contact sample time [$\mu$s]")
            stem.parent.mkdir(parents=True, exist_ok=True)
            for extension in (".pdf", ".png"):
                path = Path(str(stem) + extension)
                fig.savefig(path, dpi=200)
                print("Figure:", path)
        finally:
            plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="CLI results containing run_status.json")
    parser.add_argument(
        "--plot", type=Path, metavar="STEM", help="save STEM.pdf and STEM.png from history.jsonl"
    )
    typesetting = parser.add_mutually_exclusive_group()
    typesetting.add_argument(
        "--tex",
        action="store_true",
        help="require LaTeX typesetting for plots (auto when installed)",
    )
    typesetting.add_argument(
        "--no-tex", action="store_true", help="use Matplotlib typesetting without external LaTeX"
    )
    args = parser.parse_args(argv)
    try:
        status = _read_status(args.directory / "run_status.json")
        _print_status(status, args.directory)
        last, rows = _read_history(args.directory / "history.jsonl", collect=bool(args.plot))
        if last is not None:
            _print_observation(last)
        if args.plot:
            _plot_history(rows, args.plot, tex=args.tex, no_tex=args.no_tex)
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as exc:
        parser.exit(2, f"run inspection refused: {exc}\n")
    # Success means the report was read, not that the simulation is
    # adequate.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
