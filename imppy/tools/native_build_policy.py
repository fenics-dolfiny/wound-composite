"""Inspect native source/artifact identity; record completed builds.

Inspection is read-only. Local generated commands describe the configured
build tree, which need not have produced a relocated extension. A build
record is written only with --record-build and a matching configured stamp.
"""

import argparse
import hashlib
import importlib
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import sysconfig
import tempfile
from contextlib import suppress
from datetime import UTC, datetime
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import NotRequired, TypedDict

    class _Binary(TypedDict):
        binary: str
        source_sha256: str
        binary_sha256: str

    class _Artifact(_Binary):
        domain: str
        companions: NotRequired[list[_Binary]]

    class _HistoricalBuild(TypedDict):
        path: str
        status: str
        issues: NotRequired[list[str]]
        manifest_sha256: NotRequired[str]
        record: NotRequired[dict[str, object]]

    class _ConfiguredBuild(TypedDict):
        directory: str
        status: str
        flags_policy: str
        source_sha256: str | None
        matches_artifact: bool
        issue: NotRequired[str]
        compile_commands_or_flags: NotRequired[list[str]]
        link_commands: NotRequired[str]
        compile_targets: NotRequired[list[str]]

    class _Inspection(_Artifact):
        schema: int
        mode: str
        runtime_source_match: bool
        configured_build: _ConfiguredBuild
        build_record: _HistoricalBuild
        scope: str
        original_object_compilation_proven: bool


def build_directory(root: Path, domain: str) -> Path:
    """Resolve layout after the CLI has selected its source checkout."""
    from imppy.cpp._native_layout import build_directory as directory

    return directory(root, domain)


REGNCONTROL_COMPANIONS = ("_imppy_sparse_coarse_worker", "_imppy_limit_exec")


def command_tokens(command: str) -> list[str]:
    """Tokenize generated commands without interpreting shell syntax."""
    return shlex.split(command)


def _compile_command(tokens: list[str]) -> bool:
    return "-c" in tokens


def _command_output(tokens: list[str], *, compile: bool = False) -> str:
    if "-o" in tokens:
        index = tokens.index("-o")
        return tokens[index + 1].replace("\\", "/") if index + 1 < len(tokens) else ""
    for index, token in enumerate(tokens):
        prefix = "/fo" if compile else "/out:"
        if token.lower().startswith(prefix):
            value = token[len(prefix) :]
            if not value and index + 1 < len(tokens):
                value = tokens[index + 1]
            return value.replace("\\", "/")
    return ""


def _openmp_option(token: str) -> bool:
    token = token.lower()
    if token.startswith(("/clang:", "-clang:")):
        token = token[len("/clang:") :]
    return token.startswith(("-fopenmp", "/openmp", "/qopenmp"))


def _make_companions(build: Path, domain: str) -> tuple[str, ...]:
    """Use current generated dependencies, not leftover directories."""
    dependency = Path(build) / "CMakeFiles/Makefile2"
    if domain != "regncontrol" or not dependency.is_file():
        return ()
    contents = dependency.read_text()
    return tuple(
        name
        for name in REGNCONTROL_COMPANIONS
        if re.search(
            r"^CMakeFiles/_regncontrol_cpp\.dir/all:\s+CMakeFiles/"
            + re.escape(name)
            + r"\.dir/all\s*$",
            contents,
            re.MULTILINE,
        )
    )


def _check_companion_flags(name: str, command: str) -> None:
    """Ensure the process boundary inherits no parent OpenMP runtime."""
    check_flags(command)
    tokens = command_tokens(command)
    if any(_openmp_option(token) for token in tokens):
        raise ValueError(f"{name}: isolated companion has an OpenMP runtime")


def check_flags(flags: str) -> None:
    """Keep finite-value guards meaningful; no mirror-arithmetic policy.

    FMA, LTO, CPU targeting and builtin arithmetic are eligible for
    numerical qualification. This provenance check cannot qualify any of
    them by itself. Global finite-math assumptions remain incompatible with
    this code's NaN/ infinity refusal checks; changing that needs
    independently compiled guards.
    """
    tokens = command_tokens(flags)
    forbidden = (
        "-ffast-math",
        "-Ofast",
        "-ffinite-math-only",
        "-funsafe-math-optimizations",
        "-fno-honor-nans",
        "-fno-honor-infinities",
    )
    for index, token in enumerate(tokens):
        option = (
            token[len("/clang:") :] if token.lower().startswith(("/clang:", "-clang:")) else token
        )
        # A command string cannot establish the contents, working directory
        # or lifetime of an external response file. Refuse opaque options
        # before certifying flags, including files forwarded to compiler
        # subtools.
        indirect = option.startswith("@")
        if option.startswith(("-Wl,", "-Wa,", "-Wp,")):
            indirect |= any(part.startswith("@") for part in option.split(",")[1:])
        if indirect:
            raise ValueError(
                f"cannot inspect build response-file option: {token}; "
                "configure explicit compiler/linker flags instead"
            )
        if (
            option.lower().startswith(("/fp:fast", "-fp:fast"))
            # Clang's combined profiles include already-forbidden unsafe
            # optimizations; aggressive also implies finite-only
            # arithmetic.
            or option in ("-ffp-model=fast", "-ffp-model=aggressive")
            or any(option == flag or option.startswith(flag + "=") for flag in forbidden)
        ):
            raise ValueError(f"build invalidates current finite-value guards: {token}")


def effective_commands(
    build: Path, domain: str, *, companions: bool = True
) -> tuple[list[str], str]:
    """Read Makefile flags or ask Ninja for commands, building nothing."""
    build = Path(build)
    directory = build / "CMakeFiles" / f"_{domain}_cpp.dir"
    if (directory / "flags.make").is_file():
        link = (directory / "link.txt").read_text()
        targets = [directory]
        binding = build / "CMakeFiles" / "_contact_cpp_bindings.dir"
        # CMake leaves obsolete target directories behind when switching
        # configurations. Only the CURRENT module link makes a target
        # active.
        if domain == "contact" and _contact_binding_linked(link):
            if not (binding / "flags.make").is_file():
                raise ValueError("contact: missing linked binding-target flags")
            targets.append(binding)
        if domain == "regncontrol" and companions:
            for name in _make_companions(build, domain):
                companion = build / "CMakeFiles" / (name + ".dir")
                if (
                    not (companion / "flags.make").is_file()
                    or not (companion / "link.txt").is_file()
                ):
                    raise ValueError(
                        f"regncontrol: missing configured companion commands for {name}"
                    )
                targets.append(companion)
                link += "\n" + (companion / "link.txt").read_text()
        compiles = []
        for target in targets:
            flags = (target / "flags.make").read_text()
            if re.search(r"^CXX_FLAGS = (.*)$", flags, re.MULTILINE) is None:
                raise ValueError(f"{domain}: missing generated CXX_FLAGS for {target.name}")
            # ABI and injected options may also reside in
            # definitions/includes.
            options = re.findall(r"^CXX_(?:DEFINES|INCLUDES|FLAGS) = (.*)$", flags, re.MULTILINE)
            command = " ".join(options)
            if target.name[:-4] in REGNCONTROL_COMPANIONS:
                _check_companion_flags(target.name[:-4], command)
            compiles.append(command)
        return compiles, link
    # Ninja exposes effective commands without Makefile flags/link files.
    cache = (build / "CMakeCache.txt").read_text()
    ninja = re.search(r"^CMAKE_MAKE_PROGRAM:[^=]*=(.+)$", cache, re.MULTILINE)
    if not (build / "build.ninja").is_file() or ninja is None:
        raise ValueError(f"{domain}: unsupported generated commands in {build}")
    result = subprocess.run(
        [ninja.group(1), "-C", str(build), "-t", "commands", f"_{domain}_cpp"],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    commands = result.stdout
    compiles = [line for line in commands.splitlines() if _compile_command(command_tokens(line))]
    if domain == "regncontrol" and not companions:
        compiles = [
            line
            for line in compiles
            if not any(
                "CMakeFiles/" + name + ".dir/" in line.replace("\\", "/")
                for name in REGNCONTROL_COMPANIONS
            )
        ]
    if not compiles:
        raise ValueError(f"{domain}: no generated compilation commands")
    if domain == "regncontrol":
        for command in compiles:
            for name in REGNCONTROL_COMPANIONS:
                if "CMakeFiles/" + name + ".dir/" in command.replace("\\", "/"):
                    _check_companion_flags(name, command)
    return compiles, commands


def _contact_binding_linked(link: str) -> bool:
    """Require module linking, not a compile output or stale directory."""
    for line in link.splitlines():
        tokens = command_tokens(line)
        if (
            not _compile_command(tokens)
            and any(
                t.lower() in ("-shared", "-bundle", "-dynamiclib", "/dll", "-dll") for t in tokens
            )
            and any(
                token.replace("\\", "/").endswith(
                    (
                        "CMakeFiles/_contact_cpp_bindings.dir/bindings.cpp.o",
                        "CMakeFiles/_contact_cpp_bindings.dir/bindings.cpp.obj",
                    )
                )
                for token in tokens
            )
        ):
            return True
    return False


def _contact_compile_targets(
    build: Path, domain: str, compiles: list[str], *, link: str
) -> list[str] | None:
    """Identify the two reviewed contact targets; change no old records."""
    if domain != "contact":
        return None
    build = Path(build)
    directory = build / "CMakeFiles"
    if not _contact_binding_linked(link):
        return None
    if (directory / "_contact_cpp.dir/flags.make").is_file():
        if not (directory / "_contact_cpp_bindings.dir/flags.make").is_file() or len(compiles) != 2:
            raise ValueError("contact: incomplete split-target compilation evidence")
        return ["_contact_cpp", "_contact_cpp_bindings"]
    outputs = []
    for command in compiles:
        tokens = command_tokens(command)
        output = _command_output(tokens, compile=True)
        outputs.append(output)
    # These commands come from Ninja's CURRENT _contact_cpp dependency
    # closure. Its module link must use the binding object before labels
    # are interpreted.
    targets = []
    for output in outputs:
        match = re.search(r"(?:^|/)CMakeFiles/(_contact_cpp(?:_bindings)?)\.dir/", output)
        if match is None:
            raise ValueError("contact: unreviewed Ninja compile target")
        targets.append(match.group(1))
    return targets


def check_domain(root: Path, domain: str, *, build: Path | None = None) -> None:
    """Inspect effective compilation and linking, with injected options."""
    _validated_commands(root, domain, build=build)


def _validated_commands(
    root: Path, domain: str, *, build: Path | None = None
) -> tuple[list[str], str]:
    """Discover and validate one command snapshot to inspect or record.

    Reuse these exact commands in the resulting report. A second discovery
    would repeat filesystem/Ninja work and could observe a different build
    configuration from the one whose flags were checked.
    """
    root = Path(root)
    source = (root / "imppy" / domain / "cpp" / "CMakeLists.txt").read_text()
    # Match actual commands, not explanatory comments.
    source = re.sub(r"#[^\n]*", "", source)
    compiles, link = effective_commands(build or build_directory(root, domain), domain)
    for command in compiles:
        check_flags(command)
    for name in ("CL", "_CL_", "CXXFLAGS", "LDFLAGS"):
        check_flags(os.environ.get(name, ""))
    targets = _contact_compile_targets(
        build or build_directory(root, domain), domain, compiles, link=link
    )
    split = domain == "contact" and "add_library(_contact_cpp_bindings OBJECT" in source
    if split and targets is None:
        raise ValueError("contact: missing configured binding-object target")
    if targets is not None:
        configured_source_stamp(compiles, domain, targets=targets)
    if (
        domain == "regncontrol"
        and sys.platform.startswith("linux")
        and "add_executable(_imppy_sparse_coarse_worker" in source
    ):
        active_build = Path(build or build_directory(root, domain))
        if (active_build / "CMakeFiles/_regncontrol_cpp.dir/flags.make").is_file():
            if _make_companions(active_build, domain) != REGNCONTROL_COMPANIONS:
                raise ValueError("regncontrol: module is not configured to build both companions")
        else:
            for name in REGNCONTROL_COMPANIONS:
                if sum("CMakeFiles/" + name + ".dir/" in command for command in compiles) != 1:
                    raise ValueError(
                        "regncontrol: missing/repeated companion compilation for " + name
                    )
        # Reuse tokens only in this validation, preserving lazy error
        # ordering.
        tokenize_link = cache(command_tokens)
        for name in REGNCONTROL_COMPANIONS:
            outputs = []
            for line in link.splitlines():
                tokens = tokenize_link(line)
                if not _compile_command(tokens) and _command_output(tokens):
                    output = Path(_command_output(tokens)).name
                    outputs.append(output)
                    if output == name and any(
                        _openmp_option(token)
                        or token in ("-lgomp", "-lomp", "-liomp5")
                        or re.search(r"lib(?:gomp|iomp5|omp)\.", token)
                        for token in tokens
                    ):
                        raise ValueError("regncontrol: isolated companion links OpenMP: " + name)
            if outputs.count(name) != 1:
                raise ValueError(
                    f"regncontrol: missing or repeated current companion link for {name}"
                )
    check_flags(link)
    return compiles, link


def configured_source_stamp(
    compiles: list[str], domain: str, *, targets: list[str] | None = None
) -> str:
    """Check legacy uniform stamps or the attested contact split."""
    prefix = "-D" + domain.upper() + "_CPP_SOURCE_SHA256="
    stamps = []
    if not isinstance(compiles, (list, tuple)) or any(
        not isinstance(line, str) for line in compiles
    ):
        raise ValueError(f"{domain}: configured compile commands must be a sequence of strings")
    if targets is not None:
        if (
            domain != "contact"
            or not isinstance(targets, (list, tuple))
            or len(targets) != len(compiles)
            or set(targets) != {"_contact_cpp", "_contact_cpp_bindings"}
            or targets.count("_contact_cpp_bindings") != 1
        ):
            raise ValueError(f"{domain}: invalid split-target compilation evidence")
    for index, command in enumerate(compiles):
        values = {
            token[len(prefix) :].strip("\\\"'")
            for token in command_tokens(command)
            if token.startswith(prefix)
        }
        if targets is not None and targets[index] == "_contact_cpp":
            if values:
                raise ValueError("contact: numerical target unexpectedly carries the source stamp")
            continue
        if len(values) != 1 or not next(iter(values)):
            raise ValueError(f"{domain}: missing or conflicting configured source stamp")
        stamps.append(next(iter(values)))
    if not stamps or len(set(stamps)) != 1:
        raise ValueError(f"{domain}: configured compile lines disagree on source stamp")
    return stamps[0]


def artifact_record(root: Path, domain: str) -> "tuple[Path, _Artifact]":
    """Check runtime sources and identify the artifact, without writing."""
    root = Path(root).resolve()
    owner = importlib.import_module(f"imppy.{domain}.kernels")
    expected_owner = root / "imppy" / domain / "kernels.py"
    owner_path = getattr(owner, "__file__", None)
    if owner_path is None or Path(owner_path).resolve() != expected_owner:
        raise ValueError(
            f"{domain}: loaded runtime owner belongs to another checkout; use a fresh process"
        )
    expected = owner.cpp_source_sha256()
    extension = importlib.import_module(f"imppy.{domain}.cpp._{domain}_cpp")
    binary_path = getattr(extension, "__file__", None)
    if binary_path is None:
        raise ValueError(f"{domain}: loaded extension has no binary path")
    binary = Path(binary_path)
    from imppy.cpp._native_layout import package_directory

    if binary.parent.resolve() != package_directory(root / "imppy" / domain / "cpp"):
        raise ValueError(
            f"{domain}: loaded extension belongs to another checkout; use a fresh process"
        )
    if extension.SOURCE_SHA256 != expected:
        raise ValueError(f"{domain}: cannot record a stale artifact")
    identity: _Artifact = dict(
        domain=domain,
        source_sha256=expected,
        binary=binary.name,
        binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
    )
    companions = getattr(owner, "_CPP_COMPANIONS", ())
    if companions:
        if domain != "regncontrol" or tuple(companions) != REGNCONTROL_COMPANIONS:
            raise ValueError(f"{domain}: unreviewed native companion contract")
        records: list[_Binary] = []
        for name in companions:
            path = binary.parent / name
            if not path.is_file() or path.is_symlink() or not os.access(path, os.X_OK):
                raise ValueError("regncontrol: missing/non-executable companion " + name)
            source = subprocess.run(
                [str(path), "--source-sha256"],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
            if source != expected:
                raise ValueError("regncontrol: stale companion " + name)
            records.append(
                dict(
                    binary=name,
                    source_sha256=source,
                    binary_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
        identity["companions"] = records
    return binary, identity


def _sparse_dependencies(root: Path, cache: dict[str, str]) -> dict[str, Any]:
    """Attest complete configured header trees, no runtime path coupling.

    These are conservative supersets of actual include closure. Recording
    unused headers is preferable to inferring completeness from a few
    files.
    """
    eigen: list[str] | Path
    eigen = cache.get("IMPPY_REGNCONTROL_EIGEN_INCLUDE_DIR", "").split(";")
    eigen_version = cache.get("IMPPY_REGNCONTROL_EIGEN_VERSION", "")
    if len(eigen) != 1 or not eigen[0] or not re.fullmatch(r"\d+\.\d+\.\d+", eigen_version):
        raise ValueError("regncontrol: missing configured Eigen header tree/version")
    eigen = Path(eigen[0]).resolve()
    if not (eigen / "Eigen/Core").is_file():
        raise ValueError("regncontrol: configured Eigen header tree is absent")
    macros = (eigen / "Eigen/src/Core/util/Macros.h").read_text()
    components = []
    for component in ("WORLD", "MAJOR", "MINOR"):
        match = re.search(
            r"^\s*#\s*define\s+EIGEN_" + component + r"_VERSION\s+(\d+)", macros, re.MULTILINE
        )
        if match is None:
            break
        components.append(match.group(1))
    if len(components) != 3 or ".".join(components) != eigen_version:
        raise ValueError("regncontrol: configured Eigen version differs from its actual headers")

    def tree(directory: Path) -> dict[str, str]:
        files = sorted(path for path in directory.rglob("*") if path.is_file())
        if not files:
            raise ValueError("empty native dependency header tree: " + str(directory))
        return {
            path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files
        }

    vendor = Path(root) / "imppy/regncontrol/cpp/piqp"
    configured_piqp = cache.get("IMPPY_REGNCONTROL_PIQP_INCLUDE_DIR", "")
    if (
        not configured_piqp
        or Path(configured_piqp).resolve() != (vendor / "include").resolve()
        or cache.get("IMPPY_REGNCONTROL_PIQP_VERSION") != "0.7.0"
    ):
        raise ValueError("regncontrol: missing exact configured PIQP0.7.0 header tree")
    provenance = json.loads((vendor / "PROVENANCE.json").read_text())
    if (
        provenance.get("project") != "PIQP"
        or provenance.get("version") != "0.7.0"
        or provenance.get("commit") != "dfb7881f850b0e39e4b40db9257399dcfdb81efc"
        or provenance.get("license") != "BSD-2-Clause"
    ):
        raise ValueError("regncontrol: unreviewed PIQP dependency identity")
    vendor_files = tree(vendor)
    if set(vendor_files) - {"PROVENANCE.json"} != set(provenance["files"]) or any(
        vendor_files.get(name) != digest for name, digest in provenance["files"].items()
    ):
        raise ValueError("regncontrol: vendored PIQP source differs from its pinned manifest")
    return dict(
        scope="complete configured dependency header trees; conservative superset of actual "
        "include closure",
        eigen=dict(
            version=eigen_version,
            configured_include=str(eigen),
            license="MPL-2.0",
            files=tree(eigen),
        ),
        piqp=dict(
            provenance=provenance,
            configured_include=configured_piqp,
            license="BSD-2-Clause",
            files=vendor_files,
        ),
    )


def _exact_dependencies(cache: dict[str, str], domain: str) -> dict[str, dict[str, object]]:
    """Bind the configured exact backend's headers and shared object."""
    if domain not in ("contact", "regncontrol"):
        raise ValueError("unsupported exact dependency domain: " + domain)
    prefix = "IMPPY_" + domain.upper() + "_"
    include = Path(cache[prefix + "GMP_INCLUDE_DIR"]).resolve()
    library = Path(cache[prefix + "GMP_LIBRARY"]).resolve()
    boost = Path(cache[prefix + "BOOST_INCLUDE_DIR"]).resolve()
    header = include / "gmp.h"
    if not header.is_file() or not library.is_file() or library.suffix == ".a":
        raise ValueError(domain + ": configured shared GMP development files are absent")
    definitions = header.read_text()
    components = []
    for name in ("VERSION", "VERSION_MINOR", "VERSION_PATCHLEVEL"):
        found = re.search(
            r"^#define\s+__GNU_MP_" + name + r"\s+(\d+)\s*$", definitions, re.MULTILINE
        )
        if found is None:
            raise ValueError(domain + ": configured GMP header has no complete version")
        components.append(int(found.group(1)))
    version_string = ".".join(map(str, components))
    if version_string != cache[prefix + "GMP_VERSION"] or tuple(components) < (6, 3, 0):
        raise ValueError(domain + ": configured GMP header version differs or is unsupported")
    boost_headers = [
        boost / name
        for name in (
            "boost/version.hpp",
            "boost/multiprecision/gmp.hpp",
            "boost/multiprecision/rational_adaptor.hpp",
            "boost/multiprecision/detail/generic_interconvert.hpp",
        )
    ]
    if not all(path.is_file() for path in boost_headers):
        raise ValueError(domain + ": configured Boost exact-conversion headers are absent")
    match = re.search(
        r"^#define BOOST_VERSION (\d+)\s*$", boost_headers[0].read_text(), re.MULTILINE
    )
    if (
        match is None
        or int(match.group(1)) < 108300
        or match.group(1) != cache[prefix + "BOOST_VERSION"]
    ):
        raise ValueError(domain + ": configured Boost header version differs or is unsupported")

    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    result = dict(
        gmp=dict(
            version=version_string,
            configured_include=str(include),
            header=str(header),
            header_sha256=digest(header),
            library=str(library),
            library_sha256=digest(library),
            boost_version=int(match.group(1)),
            boost_headers={str(path): digest(path) for path in boost_headers},
        )
    )
    return result


def _contact_exact_dependencies(cache: dict[str, str]) -> dict[str, dict[str, object]]:
    """Preserve the contact build-record interface and record shape."""
    return _exact_dependencies(cache, "contact")


def build_record(
    root: Path, domain: str, *, build: Path | None = None
) -> tuple[Path, dict[str, Any]]:
    """Record the checked artifact and environment (no portability claim).

    An incremental build may reuse objects. Compiler/library versions
    describe this successful check, not independently proven original
    object provenance. The binary digest ties this record to the exact
    artifact archived with it.
    """
    root = Path(root)
    build = Path(build) if build is not None else build_directory(root, domain)
    compiles, link = _validated_commands(root, domain, build=build)
    binary, identity = artifact_record(root, domain)
    targets = _contact_compile_targets(build, domain, compiles, link=link)
    configured = configured_source_stamp(compiles, domain, targets=targets)
    if configured != identity["source_sha256"]:
        raise ValueError(
            f"{domain}: configured source stamp {configured} differs from "
            f"the artifact {identity['source_sha256']}; refusing to replace build provenance"
        )
    cache = dict(
        re.findall(
            r"^([^#/:\n][^:\n]*):[^=\n]*=(.*)$",
            (build / "CMakeCache.txt").read_text(),
            re.MULTILINE,
        )
    )
    compiler = cache["CMAKE_CXX_COMPILER"]
    compiler_version = subprocess.run(
        [compiler, "--version"], check=True, capture_output=True, text=True, timeout=20
    ).stdout
    versions: dict[str, str | None] = {}
    for name in ("numpy", "pybind11", "mpi4py"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    record: dict[str, Any] = {
        "schema": 2,
        "checked_at": datetime.now(UTC).isoformat(),
        "scope": "successful compilation with matching configured stamp; numerical admission "
        "belongs to the public loader; "
        "incremental objects may be reused; original object compilation is not "
        "independently proven",
        **identity,
        "build_directory": str(build.resolve()),
        "configured_source_sha256": configured,
        "compiler": compiler,
        "compiler_version_at_check": compiler_version,
        "generator": cache.get("CMAKE_GENERATOR"),
        "compile_commands_or_flags": compiles,
        "link_commands": link,
        "python": sys.version,
        "python_abi": sysconfig.get_config_var("SOABI"),
        "packages_at_check": versions,
        "machine": platform.machine(),
    }
    if targets is not None:
        record["compile_targets"] = targets
    if domain == "regncontrol":
        record["dependency_headers"] = _sparse_dependencies(root, cache)
    if domain == "contact" and "IMPPY_CONTACT_GMP_VERSION" in cache:
        record["external_dependencies"] = _contact_exact_dependencies(cache)
    if domain == "regncontrol" and "IMPPY_REGNCONTROL_GMP_VERSION" in cache:
        record["external_dependencies"] = _exact_dependencies(cache, domain)
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file() and "-march=native" in "\n".join([*compiles, link]):
        record["native_cpu_at_check"] = sorted(
            set(re.findall(r"^(?:model name|flags)\s*:\s*(.*)$", cpuinfo.read_text(), re.MULTILINE))
        )
    return binary.parent / "build_manifest.json", record


def _inspect_build_record(
    path: Path, identity: "Mapping[str, object]", domain: str
) -> "_HistoricalBuild":
    """Read and validate historical provenance; rewrite no artifact."""
    previous: _HistoricalBuild = dict(path=str(path), status="missing")
    if path.exists():
        try:
            data = path.read_bytes()
            record = json.loads(data)
            if not isinstance(record, dict):
                raise ValueError("build record must be an object")
            issues = [
                f"{key} differs from the artifact"
                for key, value in identity.items()
                if record.get(key) != value
            ]
            if (
                "configured_source_sha256" in record
                and record["configured_source_sha256"] != identity["source_sha256"]
            ):
                issues.append("recorded configured source stamp differs from the artifact")
            try:
                recorded_stamp = configured_source_stamp(
                    record["compile_commands_or_flags"],
                    domain,
                    targets=record.get("compile_targets"),
                )
                if recorded_stamp != identity["source_sha256"]:
                    issues.append("recorded compile source stamp differs from the artifact")
                for command in record["compile_commands_or_flags"]:
                    check_flags(command)
                if not isinstance(record["link_commands"], str):
                    raise ValueError("recorded link_commands must be a string")
                check_flags(record["link_commands"])
            except (KeyError, TypeError, ValueError) as error:
                issues.append(str(error))
            previous["status"] = "inconsistent" if issues else "artifact_bound_build_check"
            previous["issues"] = issues
            previous["manifest_sha256"] = hashlib.sha256(data).hexdigest()
            previous["record"] = record
        except (OSError, ValueError, TypeError) as error:
            previous["status"] = "unreadable"
            previous["issues"] = [str(error)]
    return previous


def inspect_record(root: Path, domain: str, *, build: Path | None = None) -> "_Inspection":
    """Report current configuration apart from the artifact-bound record.

    A missing or inconsistent historical record does not invalidate a
    matching runtime source stamp. It does leave original build provenance
    unverified. In particular, never replace the record from a relocated
    artifact with the receiving checkout's unrelated generated compilation
    commands.
    """
    root = Path(root)
    build = Path(build) if build is not None else build_directory(root, domain)
    binary, identity = artifact_record(root, domain)
    directory = str(build.resolve())
    configuration: _ConfiguredBuild
    try:
        compiles, link = _validated_commands(root, domain, build=build)
    except FileNotFoundError as error:
        # Relocated source-bound modules remain inspectable without their
        # original generated build tree. This is no claim about its flags.
        configuration = dict(
            directory=directory,
            status="absent" if not build.exists() else "incomplete",
            flags_policy="unmeasured",
            source_sha256=None,
            matches_artifact=False,
            issue=str(error),
        )
    else:
        configuration = dict(
            directory=directory,
            status="present",
            flags_policy="passed",
            compile_commands_or_flags=compiles,
            link_commands=link,
            source_sha256=None,
            matches_artifact=False,
        )
        try:
            targets = _contact_compile_targets(build, domain, compiles, link=link)
            configured = configured_source_stamp(compiles, domain, targets=targets)
            if targets is not None:
                configuration["compile_targets"] = targets
            configuration["source_sha256"] = configured
            configuration["matches_artifact"] = configured == identity["source_sha256"]
        except ValueError as error:
            configuration["issue"] = str(error)
    previous = _inspect_build_record(binary.parent / "build_manifest.json", identity, domain)
    return dict(
        schema=2,
        mode="read_only_inspection",
        **identity,
        runtime_source_match=True,
        configured_build=configuration,
        build_record=previous,
        scope="Runtime source identity and local configured flag policy; "
        "configured commands do not establish original compilation provenance",
        original_object_compilation_proven=False,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=("contact", "constitutive", "regncontrol"))
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="source/runtime checkout to inspect",
    )
    parser.add_argument(
        "--build",
        type=Path,
        help="actual CMake build directory; default: ROOT/build/CPYTHON_CACHE_TAG/DOMAIN",
    )
    parser.add_argument(
        "--record-build",
        action="store_true",
        help="write a build record after a successful build; configured stamp must match",
    )
    args = parser.parse_args(argv)
    sys.path.insert(0, str(args.root.resolve()))
    if not args.record_build:
        print(json.dumps(inspect_record(args.root, args.domain, build=args.build), indent=2))
        return
    path, record = build_record(args.root, args.domain, build=args.build)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(record, stream, indent=2)
            stream.write("\n")
        temporary.replace(path)
    except BaseException:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)
        raise
    print(f"native build record: {path} ({record['binary_sha256'][:12]})")


if __name__ == "__main__":
    main()
