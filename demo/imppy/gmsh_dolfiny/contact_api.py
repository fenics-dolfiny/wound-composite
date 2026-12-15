#!/usr/bin/env python3
"""Run the small contact example via the Python mesh/solver/output API."""

import argparse
import io
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="new results directory; serial runs default to a new temporary directory",
    )
    parser.add_argument(
        "--config", type=Path, help="standard case; provide its advanced partner too"
    )
    parser.add_argument("--advanced-config", type=Path)
    args = parser.parse_args(argv)
    if bool(args.config) != bool(args.advanced_config):
        parser.error("provide both configuration paths or neither for the small example")
    from imppy.config import ConfigInput, build_config
    from imppy.mpi.execution import prepare_native_runtime

    inputs = ConfigInput.load(
        args.config or Path(__file__).with_name("plate_projectile.json"),
        advanced_json=args.advanced_config
        or Path(__file__).with_name("plate_projectile.advanced.json"),
    )
    prepare_native_runtime(inputs.parallel)
    cfg = build_config(inputs=inputs, fem_backend="dolfiny")

    import mpi4py

    mpi4py.rc.thread_level = "funneled"
    from mpi4py import MPI
    from threadpoolctl import threadpool_limits

    from imppy.geometry.generate import generate_impact_mesh
    from imppy.geometry.mesh import GmshMesh
    from imppy.mpi.execution import cpu_allocation_error, process_cpu_slots, validate_mpi_resources
    from imppy.output import RunOutput, archive_inputs, collective_io
    from imppy.reporting.output import reached_target_time
    from imppy.solver import ExplicitSolver

    comm = MPI.COMM_WORLD
    if args.output is None:
        if comm.size > 1:
            parser.error("MPI runs need --output: a directory that every rank can reach")
        args.output = Path(tempfile.mkdtemp(prefix="imppy-contact-api-")) / "results"
    from imppy.config_layout import validate_execution, validate_output_destination

    collective_io(
        comm, "example configuration admission", lambda: validate_execution(cfg, comm.size)
    )
    if comm.size > 1:
        if not cfg.parallel.use_mpi:
            parser.error("MPI needs IMPY_USE_MPI=1 and IMPY_USE_CPP=1 for the small pair")
        validate_mpi_resources(
            comm,
            cfg.output.threads,
            cfg.parallel.contact_reply_threads,
            cfg.parallel.contact_core_lending,
        )
    else:
        error = cpu_allocation_error([process_cpu_slots()], cfg.output.threads)
        if error:
            parser.error(error)
    output = collective_io(
        comm, "example output destination", lambda: validate_output_destination(cfg, args.output)
    )
    with threadpool_limits(limits={"blas": 1, "openmp": cfg.output.threads}):
        collective_io(
            comm, "example results directory", lambda: output.mkdir(parents=True), root_only=True
        )
        collective_io(
            comm,
            "example input archive",
            lambda: archive_inputs(
                cfg,
                output,
                dict(example="contact_api", configuration_files=list(inputs.files)),
                driver=__file__,
            ),
            root_only=True,
        )
        path = output / "mesh.msh"
        collective_io(
            comm, "example mesh generation", lambda: generate_impact_mesh(cfg, path), root_only=True
        )
        with GmshMesh.read(path, comm=comm, cfg=cfg) as mesh:
            solver = ExplicitSolver(
                cfg,
                mesh,
                fixed_boundary=cfg.clamped_boundaries,
                contact=True,
                output_directory=output,
                monitor=io.StringIO(),
            )
            reports = RunOutput(cfg, solver, output)
            completed = False
            try:
                reports.observe()
                while not reached_target_time(solver.time, cfg.time.t_end):
                    solver.advance(cfg.time.t_end)
                    reports.step()
                    if (solver.step - 1) % cfg.output.mon_every == 0 and not reached_target_time(
                        solver.time, cfg.time.t_end
                    ):
                        reports.observe()
                solver.finish()
                reports.observe()
                completed = True
                if comm.rank == 0:
                    print(
                        f"Completed {solver.step} accepted steps to {solver.time:.9g} s; "
                        f"output: {output}"
                    )
            finally:
                # Drain detached accepted frames on failure; do not sample
                # a possibly interrupted trial or write its optional tail
                # files.
                reports.close(accepted_state=completed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
