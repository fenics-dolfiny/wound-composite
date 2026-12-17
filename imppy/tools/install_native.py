#!/usr/bin/env python3
"""Build source-matching native modules for an IMPPY source installation.

This installer configures the native CMake projects, checks their
floating-point build policy, and admits each resulting module through its
normal runtime loader. Array-module loaders include their existing
arithmetic self-checks. Build records retain compiler, dependency, source
and artifact information for reproducing the installation.
"""

import argparse
import errno
import fcntl
import os
import re
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

ROOT = Path(__file__).resolve().parents[2]
# Script runs (build_*.sh, `install_native.py --help`) need the checkout on
# sys.path before importing imppy.
sys.path.insert(0, str(ROOT))
from imppy.cpp._native_layout import build_directory  # noqa: E402
from imppy.mpi._platform import process_affinity  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

DOMAINS = ("regncontrol", "constitutive", "contact")

# Each probe is a new interpreter: configuring or rebuilding an extension
# must never leave its previous binary resident in the installer process.
_HASH_PROGRAM = """
import importlib, sys
import mpi4py
mpi4py.rc.thread_level = 'funneled'
domain = sys.argv[1]
owner = importlib.import_module('imppy.' + domain + '.kernels')
print(owner.cpp_source_sha256())
"""

_LOAD_PROGRAM = """
import hashlib, importlib, json, pathlib, sys
import mpi4py
mpi4py.rc.thread_level = 'funneled'
domain, threads = sys.argv[1], int(sys.argv[2])
owner = importlib.import_module('imppy.' + domain + '.kernels')
owner.cpp_kernels(threads)
extension = importlib.import_module(owner._CPP_MODULE)
binary = pathlib.Path(extension.__file__).resolve()
from imppy.cpp._native_layout import package_directory
expected = package_directory(pathlib.Path.cwd() / 'imppy' / domain / 'cpp')
if binary.parent != expected:
    raise RuntimeError('loaded extension belongs to another checkout: ' + str(binary))
print(json.dumps(dict(domain=domain, source_sha256=extension.SOURCE_SHA256,
                     binary=binary.name,
                     binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                     checked='runtime loader and built-in arithmetic checks')))
"""


def positive_integer(value: "str") -> "int":
    """Validate thread/build budgets before a compiler or loader starts."""
    try:
        number = int(value)
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError("must be a positive integer")
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def require_serial_process(
    parser: "argparse.ArgumentParser",
    message: "str",
    *,
    environment: "Mapping[str, str] | None" = None,
) -> "None":
    """Reject multi-rank or malformed launcher sizes before native work."""
    environment = os.environ if environment is None else environment
    for variable in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MV2_COMM_WORLD_SIZE"):
        value = environment.get(variable, "1")
        try:
            size = positive_integer(value)
        except argparse.ArgumentTypeError:
            parser.error(f"{variable} must be a positive integer; got {value!r}")
        if size > 1:
            parser.error(message)


def default_build_jobs() -> "str":
    """Respect explicit budgets; else keep a small affinity-aware team."""
    configured = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or os.environ.get(
        "SLURM_CPUS_PER_TASK"
    )
    if configured:
        return configured
    try:
        available = len(process_affinity())
    except (OSError, RuntimeError):
        # A compiler job count may be conservative when placement is
        # unknown; MPI resource admission still requires a measured
        # affinity mask.
        available = 1
    return str(min(4, max(1, available)))


def child_output(arguments: "list[str]", environment: "Mapping[str, str]") -> "str":
    """Read a configuration value from a fresh selected interpreter."""
    return subprocess.check_output(
        [sys.executable, *arguments],
        cwd=ROOT,
        env=environment,
        universal_newlines=True,
    ).strip()


def child_program(
    program: "str",
    arguments: "list[str]",
    environment: "Mapping[str, str]",
    *,
    domain: "str | None" = None,
    verbose: "bool" = False,
) -> "None":
    result = subprocess.run(
        [sys.executable, "-B", "-c", program, *arguments],
        cwd=ROOT,
        env=environment,
        check=domain is None,
        capture_output=domain is not None,
        text=True,
    )
    if domain is not None:
        if result.returncode:
            if verbose:
                sys.stdout.write(result.stdout)
                sys.stderr.write(result.stderr)
            detail = next(
                (line for line in reversed(result.stderr.splitlines()) if line.strip()),
                f"loader exited {result.returncode}",
            )
            raise RuntimeError(
                f'{domain}: {detail}\nRebuild with: make native NATIVE_ARGS="--domain {domain}"'
            )
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)


def configure_options(
    domain: "str", args: "argparse.Namespace", environment: "Mapping[str, str]", source_hash: "str"
) -> "list[str]":
    """Supply native builders' source/interpreter/dependency options."""
    options = [
        f"-DCMAKE_BUILD_TYPE={args.build_type}",
        f"-D{domain.upper()}_CPP_SOURCE_SHA256={source_hash}",
    ]
    if getattr(args, "fresh", False):
        options.append("--fresh")
    pybind = args.pybind11_dir or environment.get("pybind11_DIR")
    if not pybind:
        pybind = child_output(["-m", "pybind11", "--cmakedir"], environment)
    options.extend([f"-DPython_EXECUTABLE={sys.executable}", f"-Dpybind11_DIR={pybind}"])
    if domain in ("contact", "regncontrol"):
        boost = environment.get("EBROOTBOOST") or environment.get("BOOST_ROOT")
        if boost:
            options.append(f"-DBoost_ROOT={boost}")
    if domain == "regncontrol":
        gmp = environment.get("GMP_ROOT") or environment.get("EBROOTGMP")
        if gmp:
            options.append(f"-DGMP_ROOT={gmp}")
        eigen = args.eigen3_dir or environment.get("Eigen3_DIR")
        if not eigen and environment.get("EBROOTEIGEN"):
            eigen = str(Path(environment["EBROOTEIGEN"]) / "share/eigen3/cmake")
        if eigen:
            options.append(f"-DEigen3_DIR={eigen}")
    return options


@contextmanager
def domain_build_lock(domain: "str") -> "Iterator[None]":
    """Refuse competing installers before they touch a family's build.

    Keep the lock file after release: unlinking it would allow a new
    process to lock another file while an existing waiter still holds this
    one.
    """
    build = build_directory(ROOT, domain)
    build.mkdir(parents=True, exist_ok=True)
    with (build / ".install.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            raise RuntimeError(f"{domain}: another native installation is using {build}") from exc
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def build_domain(
    domain: "str", args: "argparse.Namespace", environment: "Mapping[str, str]"
) -> "None":
    with domain_build_lock(domain):
        source_hash = child_output(["-c", _HASH_PROGRAM, domain], environment)
        if not re.fullmatch(r"[0-9a-f]{64}", source_hash):
            raise RuntimeError(f"{domain}: source owner did not return one SHA-256 stamp")
        build = build_directory(ROOT, domain)
        options = configure_options(domain, args, environment, source_hash)
        # CMake discards the cached generator on --fresh. Keep an explicit
        # generator or a cache that CMake will actually reuse.
        use_cache = not args.fresh and (build / "CMakeCache.txt").is_file()
        if not use_cache and not environment.get("CMAKE_GENERATOR"):
            if shutil.which("ninja", path=environment.get("PATH")) is None:
                raise RuntimeError(
                    "ninja is missing from the selected build environment; install Ninja in it"
                )
            options.extend(["-G", "Ninja"])
        subprocess.run(
            ["cmake", "-S", str(ROOT / "imppy" / domain / "cpp"), "-B", str(build), *options],
            cwd=ROOT,
            env=environment,
            check=True,
        )
        # Reject conflicting injected flags before compiling.
        child_program(
            "from imppy.tools.native_build_policy import check_domain; "
            "import pathlib, sys; check_domain(pathlib.Path.cwd(), sys.argv[1])",
            [domain],
            environment,
        )
        subprocess.run(
            ["cmake", "--build", str(build), "--parallel", str(args.jobs)],
            cwd=ROOT,
            env=environment,
            check=True,
        )
        # Private direct import records compilation/identity before public
        # admission. The record makes no mechanics-qualification claim.
        subprocess.run(
            [sys.executable, "-m", "imppy.tools.native_build_policy", domain, "--record-build"],
            cwd=ROOT,
            env=environment,
            check=True,
        )
        child_program(
            _LOAD_PROGRAM,
            [domain, str(args.threads)],
            environment,
            domain=domain,
            verbose=args.verbose,
        )


def main(argv: "list[str] | None" = None) -> "int":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--domain",
        action="append",
        choices=DOMAINS,
        help="build/check this family (repeatable; default: all three)",
    )
    parser.add_argument(
        "--jobs",
        type=positive_integer,
        default=default_build_jobs(),
        help="parallel compiler jobs (default: CMake/Slurm budget, else at most 4 available CPUs)",
    )
    parser.add_argument(
        "--build-type",
        choices=("Release", "RelWithDebInfo"),
        default="Release",
        help="build profile: Release (default) or optimized native code with debug symbols",
    )
    parser.add_argument(
        "--threads",
        type=positive_integer,
        default=os.environ.get("IMPY_THREADS", "1"),
        help="requested native thread setting; loader coupons do not establish parallel-loop "
        "coverage",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="include child loader tracebacks on admission failure",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="discard generated CMake caches before configuring (CMake >=3.24)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="check installed loaders/source stamps; do not rebuild or write build records",
    )
    parser.add_argument("--pybind11-dir", help="array modules' pybind11 CMake package directory")
    parser.add_argument(
        "--eigen3-dir", help="Eigen >=3.4 CMake package directory for the sparse proposal worker"
    )
    args = parser.parse_args(argv)
    domains = tuple(domain for domain in DOMAINS if not args.domain or domain in args.domain)
    environment = os.environ.copy()
    environment["IMPY_THREADS"] = str(args.threads)
    optimization = environment.get("PYTHONOPTIMIZE", "")
    try:
        child_optimized = int(optimization or "0") != 0
    except ValueError:
        child_optimized = bool(optimization)
    if not __debug__ or sys.flags.optimize or child_optimized:
        parser.error(
            "native loader checks require Python assertions; remove -O/-OO and PYTHONOPTIMIZE"
        )
    # Do not inherit a simulation configuration or change its model
    # options: these commands import native owners, never construct/run a
    # simulation.
    require_serial_process(
        parser, "invoke this installer once, outside mpirun", environment=environment
    )
    # build_*.sh runs this file with whatever python3 comes first.
    if sys.version_info < (3, 11):  # noqa: UP036
        parser.error("IMPPY native installation requires Python 3.11 or newer")
    if not args.check_only and shutil.which("cmake") is None:
        parser.error("cmake is not available in the selected environment")
    try:
        for domain in domains:
            print(
                f"{domain}: "
                f"{'checking installed module' if args.check_only else 'configuring and building'}",
                flush=True,
            )
            if args.check_only:
                child_program(
                    _LOAD_PROGRAM,
                    [domain, str(args.threads)],
                    environment,
                    domain=domain,
                    verbose=args.verbose,
                )
            else:
                # All families use this interpreter's same pybind11
                # package. Resolve it once per installation; source hashes
                # and loader checks still run in fresh processes for each
                # family.
                if not args.pybind11_dir:
                    args.pybind11_dir = environment.get("pybind11_DIR") or child_output(
                        ["-m", "pybind11", "--cmakedir"], environment
                    )
                build_domain(domain, args, environment)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Native installation failed: {error}\n")
    print(
        "Native installation complete: modules admitted with matching sources and runtime checks."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
