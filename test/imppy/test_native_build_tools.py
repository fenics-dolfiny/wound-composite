"""Build-tool checks that need neither FEniCS nor a native extension."""

import hashlib
import json
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import unittest
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import patch

from _process_fixture import ROOT, owner_process

from imppy.cpp import _native_layout as layout
from imppy.mpi._platform import process_affinity
from imppy.tools import check_native_threads, install_native
from imppy.tools import native_build_policy as policy
from imppy.tools.native_build_policy import artifact_record


def _run(*args: str, cwd: Path | str = ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=20)


# Child interpreters exercise real OS locks, rather than a mocked lock API.
LOCK_PROGRAM = """
from pathlib import Path
import sys
from imppy.tools import install_native
install_native.ROOT = Path(sys.argv[1])
try:
    with install_native.domain_build_lock(sys.argv[2]):
        print('acquired', flush=True)
        if sys.argv[3] == 'hold':
            sys.stdin.readline()
except RuntimeError as error:
    print(error, file=sys.stderr)
    sys.exit(7)
"""


class BuildLockTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(install_native, "ROOT", self.root))

    def child(self, domain: str = "contact") -> subprocess.CompletedProcess[str]:
        return _run(sys.executable, "-B", "-c", LOCK_PROGRAM, str(self.root), domain, "once")

    def test_competing_process_is_refused_and_release_allows_reuse(self) -> None:
        with install_native.domain_build_lock("contact"):
            result = self.child()
            self.assertEqual(result.returncode, 7, result.stderr)
            self.assertIn("another native installation", result.stderr)
            other = self.child("constitutive")
            self.assertEqual(other.returncode, 0, other.stderr)
        result = self.child()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_exception_releases_lock_without_removing_file(self) -> None:
        with self.assertRaisesRegex(ValueError, "interrupted"):
            with install_native.domain_build_lock("contact"):
                raise ValueError("interrupted")
        lock = layout.build_directory(self.root, "contact") / ".install.lock"
        self.assertTrue(lock.is_file())
        self.assertEqual(self.child().returncode, 0)

    def test_process_exit_releases_lock(self) -> None:
        with owner_process(
            self.root / "lock-owner.log",
            LOCK_PROGRAM,
            str(self.root),
            "contact",
            "hold",
            ready_timeout=15,
            exit_timeout=15,
        ) as (child, line):
            self.assertEqual(line, "acquired")
            self.assertEqual(self.child().returncode, 7)
            child.kill()
            child.wait(timeout=15)
            self.assertEqual(self.child().returncode, 0)

    def test_unrelated_lock_error_is_not_reported_as_contention(self) -> None:
        with patch.object(install_native.fcntl, "flock", side_effect=OSError(9, "bad descriptor")):
            with self.assertRaises(OSError):
                with install_native.domain_build_lock("contact"):
                    self.fail("unexpected acquisition")

    def test_installer_help_runs_without_build_dependencies(self) -> None:
        result = _run(
            sys.executable,
            "-B",
            str(ROOT / "imppy/tools/install_native.py"),
            "--help",
            cwd=self.root,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--check-only", result.stdout)


@contextmanager
def target_platform(name: str, platform: str) -> Iterator[None]:
    with (
        patch.object(sys, "platform", name),
        patch.object(sysconfig, "get_platform", return_value=platform),
    ):
        yield


class NativeLayoutTests(unittest.TestCase):
    @contextmanager
    def artifact(self, folder: str, *, foreign: bool = False) -> Iterator[tuple[Path, Path]]:
        root = Path(folder)
        package = root / "imppy/constitutive/cpp"
        selected = package / layout.bundle_tag()
        selected.mkdir(parents=True)
        directory = package / layout.cache_tag() if foreign else selected
        directory.mkdir(parents=True, exist_ok=True)
        binary = directory / "_constitutive_cpp.so"
        binary.write_bytes(b"build artifact for path verification")
        owner = ModuleType("imppy.constitutive.kernels")
        owner.__file__ = str(root / "imppy/constitutive/kernels.py")
        owner.cpp_source_sha256 = lambda: "a" * 64  # type: ignore[attr-defined]
        extension = ModuleType("imppy.constitutive.cpp._constitutive_cpp")
        extension.__file__ = str(binary)
        extension.SOURCE_SHA256 = "a" * 64  # type: ignore[attr-defined]
        with patch.dict(sys.modules, {owner.__name__: owner, extension.__name__: extension}):
            yield root, binary

    def test_build_inspector_accepts_selected_output(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with self.artifact(folder) as (root, binary):
                path, identity = artifact_record(root, "constitutive")
                self.assertEqual(path, binary)
                self.assertEqual(identity["source_sha256"], "a" * 64)
                owner = sys.modules["imppy.constitutive.kernels"]
                extension = sys.modules["imppy.constitutive.cpp._constitutive_cpp"]
                with (
                    patch.object(owner, "__file__", None),
                    self.assertRaisesRegex(ValueError, "loaded runtime owner"),
                ):
                    artifact_record(root, "constitutive")
                del extension.__file__
                with self.assertRaisesRegex(ValueError, "extension has no binary path"):
                    artifact_record(root, "constitutive")

    def test_linux_layout_is_preserved(self) -> None:
        with target_platform("linux", "linux-x86_64"):
            self.assertEqual(layout.bundle_tag(), layout.cache_tag())
            self.assertEqual(
                layout.build_directory(ROOT, "contact"),
                ROOT / "build" / layout.cache_tag() / "contact",
            )

    def test_incomplete_platform_output_never_falls_back_to_legacy(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            selected = root / layout.bundle_tag()
            selected.mkdir()
            (root / "build_manifest.json").write_text(
                json.dumps({"python_abi": sysconfig.get_config_var("SOABI")})
            )
            self.assertEqual(layout.package_directory(root), selected)

    def test_platform_output_must_be_a_directory(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / layout.bundle_tag()).touch()
            with self.assertRaisesRegex(ImportError, "real directory"):
                layout.package_directory(folder)

    def test_foreign_legacy_abi_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "build_manifest.json").write_text(
                json.dumps({"python_abi": "foreign-abi"})
            )
            with self.assertRaisesRegex(ImportError, "unqualified root"):
                layout.package_directory(folder)

    @unittest.skipUnless(shutil.which("cmake"), "CMake is optional for build-tool tests")
    def test_cmake_and_python_select_same_output_from_another_directory(self) -> None:
        with tempfile.TemporaryDirectory(prefix="imppy native ") as folder:
            script = Path(folder) / "output.cmake"
            script.write_text(
                'set(IMPPY_NATIVE_PYTHON "' + Path(sys.executable).as_posix() + '")\n'
                'include("' + (ROOT / "imppy/cpp/native_output.cmake").as_posix() + '")\n'
                'message(STATUS "IMPPY_SELECTED=${IMPPY_NATIVE_OUTPUT_DIRECTORY}")\n'
            )
            result = _run("cmake", "-P", str(script), cwd=folder)
            self.assertEqual(result.returncode, 0, result.stderr)
            expected = Path(folder).as_posix() + "/" + layout.bundle_tag()
            self.assertIn("IMPPY_SELECTED=" + expected, result.stdout)


class ProcessAffinityTests(unittest.TestCase):
    def test_build_jobs_follow_explicit_budgets_then_affinity(self) -> None:
        limits = {"CMAKE_BUILD_PARALLEL_LEVEL": "6", "SLURM_CPUS_PER_TASK": "5"}
        with (
            patch.dict("os.environ", limits) as env,
            patch.object(install_native, "process_affinity") as affinity,
        ):
            self.assertEqual(install_native.default_build_jobs(), "6")
            del env["CMAKE_BUILD_PARALLEL_LEVEL"]
            self.assertEqual(install_native.default_build_jobs(), "5")
            affinity.assert_not_called()
            del env["SLURM_CPUS_PER_TASK"]
            affinity.return_value = tuple(range(8))
            self.assertEqual(install_native.default_build_jobs(), "4")
            affinity.side_effect = OSError("no CPU mask")
            self.assertEqual(install_native.default_build_jobs(), "1")

    def test_process_affinity_is_nonempty_and_unique(self) -> None:
        affinity = process_affinity()
        self.assertTrue(affinity)
        self.assertEqual(affinity, tuple(sorted(set(affinity))))
        self.assertTrue(all(type(cpu) is int and cpu >= 0 for cpu in affinity))

    @unittest.skipUnless(
        hasattr(__import__("os"), "sched_setaffinity"), "requires process CPU placement"
    )
    def test_child_observes_restricted_affinity_and_compiler_budget(self) -> None:
        program = """
import os, sys
from imppy.mpi._platform import process_affinity
from imppy.tools.install_native import default_build_jobs
selected = process_affinity()[0]
os.sched_setaffinity(0, {selected})
for name in ('CMAKE_BUILD_PARALLEL_LEVEL', 'SLURM_CPUS_PER_TASK'):
    os.environ.pop(name, None)
if process_affinity() != (selected,) or default_build_jobs() != '1':
    raise RuntimeError('CPU admission ignored the process affinity mask')
"""
        result = _run(sys.executable, "-B", "-c", program)
        self.assertEqual(result.returncode, 0, result.stderr)


class NativeRecordTests(unittest.TestCase):
    @contextmanager
    def configured_build(self) -> Iterator[tuple[Path, Path, Path]]:
        """Fake generated commands and an artifact identity, uncompiled."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "imppy/constitutive/cpp"
            source.mkdir(parents=True)
            (source / "CMakeLists.txt").write_text(
                "add_library(_constitutive_cpp MODULE source.cpp)\n"
            )
            build = root / "build"
            target = build / "CMakeFiles/_constitutive_cpp.dir"
            target.mkdir(parents=True)
            stamp = "a" * 64
            flags = target / "flags.make"
            flags.write_text(
                f'CXX_DEFINES = -DCONSTITUTIVE_CPP_SOURCE_SHA256="{stamp}"\n'
                "CXX_INCLUDES =\nCXX_FLAGS = -O2\n"
            )
            (target / "link.txt").write_text("c++ -shared source.o -o native.so\n")
            (build / "CMakeCache.txt").write_text(
                f"CMAKE_CXX_COMPILER:FILEPATH={sys.executable}\n"
                "CMAKE_GENERATOR:INTERNAL=Unix Makefiles\n"
            )
            binary = source / "native.so"
            binary.write_bytes(b"build-tool fixture")
            identity = dict(
                domain="constitutive",
                source_sha256=stamp,
                binary=binary.name,
                binary_sha256="b" * 64,
            )
            with (
                patch.object(policy, "artifact_record", return_value=(binary, identity)),
                patch.dict("os.environ", dict(CL="", _CL_="", CXXFLAGS="", LDFLAGS="")),
            ):
                yield root, build, flags

    def test_records_publish_the_commands_that_were_checked(self) -> None:
        # A reconfigured tree must not substitute unchecked commands in a
        # record.
        discover = policy.effective_commands
        for operation in (policy.build_record, policy.inspect_record):
            with (
                self.subTest(operation=operation.__name__),
                self.configured_build() as (root, build, flags),
            ):

                def reconfigure_after_read(*args: Any, **kwargs: Any) -> Any:
                    commands = discover(*args, **kwargs)
                    flags.write_text(flags.read_text().replace("-O2", "-ffast-math"))
                    return commands

                with patch.object(
                    policy, "effective_commands", side_effect=reconfigure_after_read
                ) as reads:
                    result = operation(root, "constitutive", build=build)
                record = result[1] if isinstance(result, tuple) else result["configured_build"]
                self.assertEqual(reads.call_count, 1)
                self.assertIn("-O2", record["compile_commands_or_flags"][0])
                self.assertNotIn("-ffast-math", record["compile_commands_or_flags"][0])

    def test_inspection_reports_missing_and_mismatched_stamps(self) -> None:
        with self.configured_build() as (root, build, flags):
            original = flags.read_text()
            flags.write_text(original.replace("a" * 64, "b" * 64))
            with self.assertRaisesRegex(ValueError, "refusing to replace"):
                policy.build_record(root, "constitutive", build=build)
            flags.write_text("CXX_FLAGS = -O2\n")
            stream = StringIO()
            with patch.object(sys, "path", sys.path.copy()), redirect_stdout(stream):
                policy.main(["constitutive", "--root", str(root), "--build", str(build)])
            info = json.loads(stream.getvalue())["configured_build"]
            self.assertFalse(info["matches_artifact"])
            self.assertIn("stamp", info["issue"])
            flags.write_text("")
            with self.assertRaisesRegex(ValueError, "CXX_FLAGS"):
                policy.check_domain(root, "constitutive", build=build)

    def test_records_still_reject_unsafe_commands(self) -> None:
        for operation in (policy.build_record, policy.inspect_record):
            with (
                self.subTest(operation=operation.__name__),
                self.configured_build() as (root, build, flags),
            ):
                flags.write_text(flags.read_text().replace("-O2", "-ffast-math"))
                with self.assertRaisesRegex(ValueError, "finite-value guards"):
                    operation(root, "constitutive", build=build)

    def test_combined_profiles_cannot_bypass_configured_or_environment_checks(self) -> None:
        for profile in ("fast", "aggressive"):
            option = "-ffp-model=" + profile
            for operation in (policy.check_domain, policy.build_record, policy.inspect_record):
                with (
                    self.subTest(profile=profile, operation=operation.__name__),
                    self.configured_build() as (root, build, flags),
                ):
                    flags.write_text(flags.read_text().replace("-O2", option))
                    with self.assertRaisesRegex(ValueError, "finite-value guards"):
                        operation(root, "constitutive", build=build)
            with self.configured_build() as (root, build, _):
                for variable in ("CL", "_CL_", "CXXFLAGS", "LDFLAGS"):
                    with (
                        self.subTest(profile=profile, variable=variable),
                        patch.dict("os.environ", {variable: option}),
                        self.assertRaisesRegex(ValueError, "finite-value guards"),
                    ):
                        policy.check_domain(root, "constitutive", build=build)

    def test_historical_link_commands_must_be_strings(self) -> None:
        with self.configured_build() as (root, build, _):
            path, record = policy.build_record(root, "constitutive", build=build)
            identity = {
                key: record[key] for key in ("domain", "source_sha256", "binary", "binary_sha256")
            }
            value: object
            for value in (None, [], {}, 17, False):
                with self.subTest(value=value):
                    path.write_text(json.dumps({**record, "link_commands": value}))
                    original = path.read_bytes()
                    result = policy._inspect_build_record(path, identity, "constitutive")
                    self.assertEqual(result["status"], "inconsistent")
                    self.assertIn("recorded link_commands must be a string", result["issues"])
                    self.assertEqual(path.read_bytes(), original)
            del record["link_commands"]
            path.write_text(json.dumps(record))
            result = policy._inspect_build_record(path, identity, "constitutive")
            self.assertEqual(result["status"], "inconsistent")
            self.assertTrue(result["issues"])

    def test_valid_historical_record_is_inspected_without_rewriting(self) -> None:
        with self.configured_build() as (root, build, _):
            path, record = policy.build_record(root, "constitutive", build=build)
            path.write_text(json.dumps(record, indent=2) + "\n")
            original = path.read_bytes()
            result = policy.inspect_record(root, "constitutive", build=build)
            previous = result["build_record"]
            self.assertEqual(previous["status"], "artifact_bound_build_check")
            self.assertEqual(previous["issues"], [])
            self.assertEqual(previous["record"], record)
            self.assertEqual(path.read_bytes(), original)

    def test_historical_and_local_provenance_are_independent(self) -> None:
        with self.configured_build() as (root, build, _):
            path, record = policy.build_record(root, "constitutive", build=build)
            for content in ("[", "[]"):
                path.write_text(content)
                result = policy.inspect_record(root, "constitutive", build=build)
                self.assertEqual(result["build_record"]["status"], "unreadable")
                self.assertTrue(result["configured_build"]["matches_artifact"])
                self.assertEqual(path.read_text(), content)

            path.write_text(json.dumps(record).replace("a" * 64, "c" * 64))
            local = root / "relocated"
            for status in ("absent", "incomplete"):
                if status == "incomplete":
                    local.mkdir()
                result = policy.inspect_record(root, "constitutive", build=local)
                current = result["configured_build"]
                self.assertEqual(current["status"], status)
                self.assertEqual(current["flags_policy"], "unmeasured")
                history = result["build_record"]
                self.assertEqual(history["status"], "inconsistent")
                for source in ("configured", "compile"):
                    self.assertIn(
                        f"recorded {source} source stamp differs from the artifact",
                        history["issues"],
                    )

    def test_standalone_check_keeps_its_no_result_interface(self) -> None:
        with self.configured_build() as (root, build, _):
            check: Callable[..., object] = policy.check_domain
            self.assertIsNone(check(root, "constitutive", build=build))

    def test_make_and_environment_response_files_cannot_bypass_validation(self) -> None:
        with self.configured_build() as (root, build, flags):
            for operation in (policy.check_domain, policy.build_record, policy.inspect_record):
                original = flags.read_text()
                flags.write_text(original.replace("-O2", "@opaque.rsp"))
                with (
                    self.subTest(operation=operation.__name__),
                    self.assertRaisesRegex(ValueError, "response-file"),
                ):
                    operation(root, "constitutive", build=build)
                flags.write_text(original)
            for variable in ("CL", "_CL_", "CXXFLAGS", "LDFLAGS"):
                with (
                    self.subTest(variable=variable),
                    patch.dict("os.environ", {variable: "@opaque.rsp"}),
                    self.assertRaisesRegex(ValueError, "response-file"),
                ):
                    policy.check_domain(root, "constitutive", build=build)

    @unittest.skipUnless(shutil.which("ninja"), "Ninja is optional for build-tool tests")
    def test_ninja_response_file_is_refused_before_any_compilation(self) -> None:
        with self.configured_build() as (root, build, flags):
            flags.unlink()
            with (build / "CMakeCache.txt").open("a") as stream:
                stream.write(f"CMAKE_MAKE_PROGRAM:FILEPATH={shutil.which('ninja')}\n")
            (build / "build.ninja").write_text(
                "rule cxx\n  command = c++ -c @opaque.rsp -o object.o\n"
                "build _constitutive_cpp: cxx source.cpp\n"
            )
            with self.assertRaisesRegex(ValueError, "response-file"):
                policy.check_domain(root, "constitutive", build=build)
            self.assertFalse((build / "object.o").exists())


class NativeDependencyTests(unittest.TestCase):
    def test_sparse_headers_match_the_configured_and_shipped_versions(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            eigen = root / "include"
            macros = eigen / "Eigen/src/Core/util/Macros.h"
            macros.parent.mkdir(parents=True)
            (eigen / "Eigen/Core").touch()
            macros.write_text(
                "#define EIGEN_WORLD_VERSION 3\n"
                "#define EIGEN_MAJOR_VERSION 4\n"
                "#define EIGEN_MINOR_VERSION 1\n"
            )
            vendor = Path("imppy/regncontrol/cpp/piqp")
            local = shutil.copytree(ROOT / vendor, root / vendor)
            cache = dict(
                IMPPY_REGNCONTROL_EIGEN_INCLUDE_DIR=str(eigen),
                IMPPY_REGNCONTROL_EIGEN_VERSION="3.4.1",
                IMPPY_REGNCONTROL_PIQP_INCLUDE_DIR=str(local / "include"),
                IMPPY_REGNCONTROL_PIQP_VERSION="0.7.0",
            )
            headers = policy._sparse_dependencies(root, cache)
            self.assertEqual(
                headers["eigen"]["files"],
                {
                    "Eigen/Core": hashlib.sha256(b"").hexdigest(),
                    "Eigen/src/Core/util/Macros.h": hashlib.sha256(macros.read_bytes()).hexdigest(),
                },
            )
            manifest = local / "PROVENANCE.json"
            self.assertEqual(
                headers["piqp"]["files"],
                {
                    **json.loads(manifest.read_text())["files"],
                    "PROVENANCE.json": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                },
            )
            for key, setting, reason in (
                ("EIGEN_INCLUDE_DIR", "a;b", "missing configured Eigen"),
                ("EIGEN_INCLUDE_DIR", str(root / "absent"), "header tree is absent"),
                ("PIQP_VERSION", "0.6.0", "exact configured PIQP"),
            ):
                with self.assertRaisesRegex(ValueError, reason):
                    policy._sparse_dependencies(
                        root, {**cache, "IMPPY_REGNCONTROL_" + key: setting}
                    )
            original = manifest.read_bytes()
            manifest.write_text(json.dumps({**json.loads(original), "commit": "unknown"}))
            with self.assertRaisesRegex(ValueError, "unreviewed PIQP"):
                policy._sparse_dependencies(root, cache)
            manifest.write_bytes(original)
            extra = local / "include/extra.hpp"
            extra.touch()
            with self.assertRaisesRegex(ValueError, "pinned manifest"):
                policy._sparse_dependencies(root, cache)
            extra.unlink()
            macros.write_text("#define EIGEN_WORLD_VERSION 3\n")
            with self.assertRaisesRegex(ValueError, "Eigen version differs"):
                policy._sparse_dependencies(root, cache)

    def test_exact_arithmetic_header_and_library_identity(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            library = root / "libgmp.so"
            library.write_bytes(b"shared")
            header = root / "gmp.h"
            header.write_text(
                "#define __GNU_MP_VERSION 6\n"
                "#define __GNU_MP_VERSION_MINOR 3\n"
                "#define __GNU_MP_VERSION_PATCHLEVEL 0\n"
            )
            boost = root / "boost"
            (boost / "multiprecision/detail").mkdir(parents=True)
            (boost / "version.hpp").write_text("#define BOOST_VERSION 108300\n")
            for name in ("gmp", "rational_adaptor", "detail/generic_interconvert"):
                (boost / "multiprecision" / (name + ".hpp")).write_text(name)
            cache = dict(
                IMPPY_CONTACT_GMP_INCLUDE_DIR=str(root),
                IMPPY_CONTACT_GMP_LIBRARY=str(library),
                IMPPY_CONTACT_GMP_VERSION="6.3.0",
                IMPPY_CONTACT_BOOST_INCLUDE_DIR=str(root),
                IMPPY_CONTACT_BOOST_VERSION="108300",
            )
            record = policy._contact_exact_dependencies(cache)["gmp"]
            self.assertEqual(record["library_sha256"], hashlib.sha256(b"shared").hexdigest())
            self.assertEqual(
                record["header_sha256"], hashlib.sha256(header.read_bytes()).hexdigest()
            )
            self.assertEqual(
                record["boost_headers"],
                {
                    str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in boost.rglob("*.hpp")
                },
            )
            for key, value, reason in (
                ("GMP_VERSION", "6.3.1", "GMP header version differs"),
                ("BOOST_VERSION", "108400", "Boost header version differs"),
                ("GMP_LIBRARY", str(root / "missing"), "shared GMP"),
            ):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, reason):
                    policy._contact_exact_dependencies({**cache, "IMPPY_CONTACT_" + key: value})
            (boost / "multiprecision/gmp.hpp").unlink()
            with self.assertRaisesRegex(ValueError, "Boost exact-conversion headers"):
                policy._contact_exact_dependencies(cache)
            (boost / "multiprecision/gmp.hpp").write_text("gmp")
            header.write_text("#define __GNU_MP_VERSION 6\n")
            with self.assertRaisesRegex(ValueError, "complete version"):
                policy._contact_exact_dependencies(cache)


def make_target(build: Path, name: str, flags: str, link: str = "") -> Path:
    target = build / "CMakeFiles" / (name + ".dir")
    target.mkdir(parents=True)
    if link:
        (target / "link.txt").write_text(link)
    path = target / "flags.make"
    path.write_text(f"CXX_FLAGS = {flags}\n")
    return path


class ContactBuildTests(unittest.TestCase):
    stamp = "-DCONTACT_CPP_SOURCE_SHA256=" + "a" * 64
    binding = "CMakeFiles/_contact_cpp_bindings.dir/bindings.cpp.o"
    link = f"c++ -shared {binding} -o _contact_cpp.so"

    def test_reject_inconsistent_compile_evidence(self) -> None:
        with self.assertRaisesRegex(ValueError, "disagree"):
            policy.configured_source_stamp([self.stamp, self.stamp[:-1] + "b"], "contact")
        with self.assertRaisesRegex(ValueError, "split-target"):
            policy.configured_source_stamp(
                [self.stamp], "contact", targets=["_contact_cpp_bindings"]
            )

    def test_only_linked_bindings_supply_the_stamp(self) -> None:
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict("os.environ", dict(CL="", _CL_="", CXXFLAGS="", LDFLAGS="")),
        ):
            build = Path(folder)
            numerical = make_target(build, "_contact_cpp", "-O2", self.link)
            with self.assertRaisesRegex(ValueError, "missing linked binding-target flags"):
                policy.check_domain(ROOT, "contact", build=build)
            binding = make_target(build, "_contact_cpp_bindings", self.stamp)
            policy.check_domain(ROOT, "contact", build=build)
            numerical.write_text(f"CXX_FLAGS = {self.stamp}\n")
            with self.assertRaisesRegex(ValueError, "numerical target"):
                policy.check_domain(ROOT, "contact", build=build)
            numerical.write_text("CXX_FLAGS = -O2\n")
            binding.write_text("CXX_FLAGS = -O2\n")
            with self.assertRaisesRegex(ValueError, "missing or conflicting"):
                policy.check_domain(ROOT, "contact", build=build)
            binding.write_text(f"CXX_FLAGS = {self.stamp}\n")
            numerical.with_name("link.txt").write_text("c++ -shared -o _contact_cpp.so\n")
            with self.assertRaisesRegex(ValueError, "missing configured binding-object"):
                policy.check_domain(ROOT, "contact", build=build)

    def test_ninja_identifies_each_target_from_its_object_path(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            build = Path(folder)
            (build / "build.ninja").touch()
            (build / "CMakeCache.txt").write_text("CMAKE_MAKE_PROGRAM:FILEPATH=ninja\n")
            commands = [
                f"c++ -c bindings.cpp {self.stamp} -o {self.binding}",
                "clang-cl -c law.cpp /FoCMakeFiles/_contact_cpp.dir/law.cpp.obj",
                "c++ -c patch.cpp -o CMakeFiles/_contact_cpp.dir/patch.cpp.o",
            ]
            with patch.object(subprocess, "run") as ninja:
                ninja.return_value.stdout = "\n".join([*commands, self.link])
                compiles, link = policy.effective_commands(build, "contact")
            self.assertEqual(compiles, commands)
            targets = policy._contact_compile_targets(build, "contact", compiles, link=link)
            self.assertEqual(targets, ["_contact_cpp_bindings", "_contact_cpp", "_contact_cpp"])
            self.assertEqual(
                policy.configured_source_stamp(compiles, "contact", targets=targets), "a" * 64
            )
            with self.assertRaisesRegex(ValueError, "unreviewed Ninja compile target"):
                policy._contact_compile_targets(
                    build, "contact", [*compiles, "c++ -c x.cpp -o x.o"], link=link
                )


class NativeCompanionCommandTests(unittest.TestCase):
    @contextmanager
    def configured_companions(self) -> Iterator[tuple[Path, list[str], list[str]]]:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "imppy/regncontrol/cpp"
            source.mkdir(parents=True)
            (source / "CMakeLists.txt").write_text(
                "".join(
                    f"add_executable({name} source.cpp)\n" for name in policy.REGNCONTROL_COMPANIONS
                )
            )
            names = ("_regncontrol_cpp", *policy.REGNCONTROL_COMPANIONS)
            compiles = [
                f"c++ -O2 -c source.cpp -o CMakeFiles/{name}.dir/source.cpp.o" for name in names
            ]
            links = [f"c++ CMakeFiles/{name}.dir/source.cpp.o -o {name}" for name in names]
            with (
                patch.object(policy.sys, "platform", "linux"),
                patch.dict("os.environ", dict(CL="", _CL_="", CXXFLAGS="", LDFLAGS="")),
            ):
                yield root, compiles, links

    def test_ninja_distinguishes_companion_targets(self) -> None:
        with self.configured_companions() as (root, compiles, links):
            build = policy.build_directory(root, "regncontrol")
            build.mkdir(parents=True, exist_ok=True)
            (build / "CMakeCache.txt").write_text("CMAKE_MAKE_PROGRAM:FILEPATH=ninja\n")
            with self.assertRaisesRegex(ValueError, "unsupported generated"):
                policy.effective_commands(build, "regncontrol")
            (build / "build.ninja").touch()
            with patch.object(subprocess, "run") as ninja:
                ninja.return_value.stdout = "\n".join(links)
                with self.assertRaisesRegex(ValueError, "no generated compilation"):
                    policy.effective_commands(build, "regncontrol")
                ninja.return_value.stdout = "\n".join(compiles + links)
                self.assertEqual(policy.effective_commands(build, "regncontrol")[0], compiles)
                self.assertEqual(
                    policy.effective_commands(build, "regncontrol", companions=False)[0],
                    compiles[:1],
                )
                for name, line in zip(policy.REGNCONTROL_COMPANIONS, compiles[1:], strict=True):
                    ninja.return_value.stdout = line + " -fopenmp"
                    with self.assertRaisesRegex(ValueError, name + ".*OpenMP"):
                        policy.effective_commands(build, "regncontrol")

    def test_make_requires_both_companions_in_the_active_dependency_graph(self) -> None:
        with self.configured_companions() as (root, _, links):
            build = root / "build"
            make_target(build, "_regncontrol_cpp", "-O2", links[0])
            makefile = build / "CMakeFiles/Makefile2"
            dependencies = [
                f"CMakeFiles/_regncontrol_cpp.dir/all: CMakeFiles/{name}.dir/all\n"
                for name in policy.REGNCONTROL_COMPANIONS
            ]
            makefile.write_text("".join(dependencies))
            with self.assertRaisesRegex(ValueError, "missing configured companion commands"):
                policy.check_domain(root, "regncontrol", build=build)
            for name, link in zip(policy.REGNCONTROL_COMPANIONS, links[1:], strict=True):
                make_target(build, name, "-O2", link)
            policy.check_domain(root, "regncontrol", build=build)
            makefile.write_text(dependencies[0])
            with self.assertRaisesRegex(ValueError, "build both companions"):
                policy.check_domain(root, "regncontrol", build=build)

    def test_companion_link_tokens_are_reused_only_within_each_validation(self) -> None:
        with self.configured_companions() as (root, compiles, links):
            link = "\n".join(links)
            for attempt in range(2):
                with (
                    self.subTest(attempt=attempt),
                    patch.object(policy, "effective_commands", return_value=(compiles, link)),
                    patch.object(policy, "command_tokens", wraps=policy.command_tokens) as tokenize,
                ):
                    self.assertEqual(
                        policy._validated_commands(root, "regncontrol", build=root / "build"),
                        (compiles, link),
                    )
                for line in links:
                    self.assertEqual(
                        sum(call.args == (line,) for call in tokenize.call_args_list), 1
                    )

    def test_companion_refusals_keep_their_order(self) -> None:
        first, second = policy.REGNCONTROL_COMPANIONS
        first_error = "regncontrol: isolated companion links OpenMP: " + first
        second_error = "regncontrol: isolated companion links OpenMP: " + second
        missing_first = "regncontrol: missing or repeated current companion link for " + first
        with self.configured_companions() as (root, compiles, links):
            cases = (
                ([links[2] + " -lomp", links[1] + " -lgomp"], first_error),
                ([links[2] + " -lomp"], missing_first),
                ([links[1] + " -lgomp", 'c++ "unterminated'], first_error),
                ([links[1], links[2] + " -lomp"], second_error),
                ([links[1], links[1], links[2]], missing_first),
                ([links[1], links[2], 'c++ "unterminated'], "No closing quotation"),
            )
            for commands, expected in cases:
                with (
                    self.subTest(commands=commands),
                    patch.object(
                        policy, "effective_commands", return_value=(compiles, "\n".join(commands))
                    ),
                ):
                    with self.assertRaises(ValueError) as caught:
                        policy.check_domain(root, "regncontrol", build=root / "build")
                    self.assertEqual(str(caught.exception), expected)


class NativeRecordPublicationTests(unittest.TestCase):
    @contextmanager
    def existing_record(self) -> Iterator[tuple[Path, dict[str, Any]]]:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "build_manifest.json"
            path.write_bytes(b"previous build record\n")
            record = {"schema": 2, "binary_sha256": "b" * 64}
            with (
                patch.object(policy, "build_record", return_value=(path, record)),
                patch.object(policy.sys, "path", list(sys.path)),
            ):
                yield path, record

    def publish(self) -> None:
        policy.main(["constitutive", "--root", str(ROOT), "--record-build"])

    def test_success_atomically_replaces_record_without_cleanup_calls(self) -> None:
        with (
            self.existing_record() as (path, record),
            redirect_stdout(StringIO()) as output,
            patch.object(Path, "unlink", side_effect=AssertionError("unexpected success cleanup")),
        ):
            self.publish()
            self.assertEqual(path.read_text(), json.dumps(record, indent=2) + "\n")
            self.assertEqual(
                output.getvalue(), f"native build record: {path} ({record['binary_sha256'][:12]})\n"
            )
            self.assertEqual(list(path.parent.glob("*.tmp")), [])

    def _check_failed_publication(self, message: str, *, deny_cleanup: bool) -> None:
        for owner, method in ((policy.json, "dump"), (Path, "replace")):
            for failure in (OSError(message), KeyboardInterrupt()):
                cleanup = patch.object(
                    Path, "unlink", side_effect=PermissionError("cleanup denied")
                )
                with (
                    self.subTest(method=method, failure=type(failure).__name__),
                    self.existing_record() as (path, _),
                    patch.object(owner, method, side_effect=failure),
                    cleanup if deny_cleanup else nullcontext(),
                ):
                    with self.assertRaises(type(failure)) as caught:
                        self.publish()
                    self.assertIs(caught.exception, failure)
                    self.assertEqual(path.read_bytes(), b"previous build record\n")
                    self.assertEqual(len(list(path.parent.glob("*.tmp"))), int(deny_cleanup))

    def test_write_and_replace_failures_preserve_record_and_remove_staging_file(self) -> None:
        self._check_failed_publication("publication failed", deny_cleanup=False)

    def test_cleanup_error_cannot_replace_write_or_publication_failure(self) -> None:
        self._check_failed_publication("original publication failure", deny_cleanup=True)

    def test_temporary_file_creation_failure_keeps_original_error(self) -> None:
        failure = PermissionError("cannot create staging file")
        with (
            self.existing_record() as (path, _),
            patch.object(policy.tempfile, "NamedTemporaryFile", side_effect=failure),
            patch.object(Path, "unlink") as cleanup,
        ):
            with self.assertRaises(PermissionError) as caught:
                self.publish()
            self.assertIs(caught.exception, failure)
            self.assertEqual(path.read_bytes(), b"previous build record\n")
            cleanup.assert_not_called()


class InstallerDependencyTests(unittest.TestCase):
    def test_build_checks_policy_before_compilation_and_loads_after_recording(self) -> None:
        stamp = "b" * 64
        environment = dict(
            CMAKE_BUILD_PARALLEL_LEVEL="2",
            SLURM_CPUS_PER_TASK="8",
            pybind11_DIR="/binding",
            EBROOTBOOST="/boost",
            EBROOTGMP="/gmp",
            EBROOTEIGEN="/eigen",
        )
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(install_native, "ROOT", Path(folder)),
            patch.dict("os.environ", environment, clear=True),
            patch.object(shutil, "which", return_value="/tool"),
            patch.object(subprocess, "run") as run,
            redirect_stdout(StringIO()),
        ):
            run.return_value = subprocess.CompletedProcess([], 0, stamp + "\n", "")
            build = layout.build_directory(Path(folder), "regncontrol")
            build.mkdir(parents=True, exist_ok=True)
            (build / "CMakeCache.txt").touch()
            self.assertEqual(
                install_native.main(["--domain", "regncontrol", "--fresh", "--threads", "3"]), 0
            )
            source, configure, check, compile_command, record, load = [
                call.args[0] for call in run.call_args_list
            ]
            self.assertIn(install_native._HASH_PROGRAM, source)
            self.assertEqual(configure[-2:], ["-G", "Ninja"])
            for option in (
                "--fresh",
                f"-DREGNCONTROL_CPP_SOURCE_SHA256={stamp}",
                "-Dpybind11_DIR=/binding",
                "-DBoost_ROOT=/boost",
                "-DGMP_ROOT=/gmp",
                "-DEigen3_DIR=/eigen/share/eigen3/cmake",
            ):
                self.assertIn(option, configure)
            self.assertIn("check_domain", check[-2])
            self.assertEqual(configure[3:5], ["-B", str(build)])
            self.assertEqual(compile_command, ["cmake", "--build", str(build), "--parallel", "2"])
            self.assertEqual(record[-2:], ["regncontrol", "--record-build"])
            self.assertEqual(load[-3:], [install_native._LOAD_PROGRAM, "regncontrol", "3"])

            run.reset_mock()
            with patch.dict("os.environ", CMAKE_GENERATOR="Unix Makefiles"):
                install_native.main(["--domain", "regncontrol", "--fresh"])
            self.assertNotIn("-G", run.call_args_list[1].args[0])

            run.reset_mock()
            run.side_effect = [
                run.return_value,
                run.return_value,
                subprocess.CalledProcessError(1, check),
            ]
            with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit) as failure:
                install_native.main(["--domain", "regncontrol"])
            self.assertEqual(failure.exception.code, 1)
            self.assertIn("check_domain", errors.getvalue())
            self.assertEqual(run.call_count, 3)
            self.assertNotIn("-G", run.call_args_list[1].args[0])

    def test_failed_loader_keeps_final_cause_and_optional_details(self) -> None:
        for verbose in (False, True):
            output, errors = StringIO(), StringIO()
            with (
                patch.object(
                    subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        [], 1, "checking\n", "context\nstamp mismatch\n\n"
                    ),
                ),
                redirect_stdout(output),
                redirect_stderr(errors),
                self.assertRaisesRegex(
                    RuntimeError, "contact: stamp mismatch\\n.*--domain contact"
                ),
            ):
                install_native.child_program("check", [], {}, domain="contact", verbose=verbose)
            self.assertEqual(output.getvalue(), "checking\n" if verbose else "")
            self.assertEqual(errors.getvalue(), "context\nstamp mismatch\n\n" if verbose else "")

    def test_pybind_discovery_is_shared_only_by_builds_that_need_it(self) -> None:
        cases: tuple[tuple[list[str], dict[str, str], int, str | None], ...] = (
            ([], {}, 1, "/selected/pybind"),
            (["--pybind11-dir", "/explicit"], {}, 0, "/explicit"),
            ([], {"pybind11_DIR": "/environment"}, 0, "/environment"),
            (["--check-only"], {}, 0, None),
        )
        for arguments, overrides, discoveries, expected in cases:
            with self.subTest(arguments=arguments, overrides=overrides):
                paths = []
                environment = dict(
                    pybind11_DIR="",
                    PYTHONOPTIMIZE="",
                    OMPI_COMM_WORLD_SIZE="1",
                    PMI_SIZE="1",
                    MV2_COMM_WORLD_SIZE="1",
                )
                environment.update(overrides)
                with (
                    patch.dict("os.environ", environment),
                    redirect_stdout(StringIO()),
                    patch.object(
                        install_native, "child_output", return_value="/selected/pybind"
                    ) as query,
                    patch.object(install_native.shutil, "which", return_value="/cmake"),
                    patch.object(install_native, "child_program"),
                    patch.object(
                        install_native,
                        "build_domain",
                        side_effect=lambda domain, args, env: paths.append(args.pybind11_dir),
                    ),
                ):
                    self.assertEqual(install_native.main(arguments), 0)
                self.assertEqual(query.call_count, discoveries)
                self.assertEqual(paths, [] if "--check-only" in arguments else [expected] * 3)


class NativeSerialAdmissionTests(unittest.TestCase):
    MARKERS = ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MV2_COMM_WORLD_SIZE")

    def test_multi_rank_and_invalid_markers_refuse_before_native_work(self) -> None:
        for module in (install_native, check_native_threads):
            arguments = (
                ["--check-only", "--jobs", "1"] if module is install_native else ["--threads", "2"]
            )
            for variable in self.MARKERS:
                for value in ("2", "invalid", "", "0", "-1", "1.5"):
                    environment = dict.fromkeys(self.MARKERS, "1")
                    environment.update(
                        {
                            variable: value,
                            "PYTHONOPTIMIZE": "",
                            "IMPY_THREADS": "1",
                            "OMP_DYNAMIC": "TRUE",
                        }
                    )
                    with (
                        self.subTest(tool=module.__name__, variable=variable, value=value),
                        patch.dict("os.environ", environment),
                        redirect_stdout(StringIO()),
                        redirect_stderr(StringIO()) as errors,
                        patch.object(install_native, "child_program") as child,
                        patch.object(install_native, "build_domain") as build,
                        patch.object(check_native_threads.importlib, "import_module") as owner,
                    ):
                        with self.assertRaises(SystemExit) as failure:
                            module.main(arguments)
                        self.assertEqual(failure.exception.code, 2)
                        self.assertIn(
                            "outside mpirun"
                            if value == "2"
                            else variable + " must be a positive integer",
                            errors.getvalue(),
                        )
                        child.assert_not_called()
                        build.assert_not_called()
                        owner.assert_not_called()
                        # The thread check changes this only after
                        # admission.
                        self.assertEqual(__import__("os").environ["OMP_DYNAMIC"], "TRUE")

    def test_serial_markers_and_missing_markers_are_accepted(self) -> None:
        import argparse

        for environment in ({}, dict.fromkeys(self.MARKERS, "1")):
            with self.subTest(environment=environment):
                install_native.require_serial_process(
                    argparse.ArgumentParser(), "outside mpirun", environment=environment
                )
        environment = dict.fromkeys(self.MARKERS, "1")
        environment.update(PYTHONOPTIMIZE="", IMPY_THREADS="1")
        with (
            patch.dict("os.environ", environment),
            redirect_stdout(StringIO()),
            patch.object(install_native, "child_program") as child,
        ):
            self.assertEqual(
                install_native.main(["--check-only", "--domain", "constitutive", "--jobs", "1"]), 0
            )
        self.assertEqual(child.call_count, 1)


class CompilerCommandTests(unittest.TestCase):
    def test_opaque_response_options_are_refused_in_compilers_and_subtools(self) -> None:
        for option in (
            "@flags.rsp",
            '@"flags with spaces.rsp"',
            "/clang:@flags.rsp",
            "-clang:@flags.rsp",
            "/CLANG:@flags.rsp",
            "-Wl,@link.rsp",
            "-Wl,--as-needed,@link.rsp",
            "-Wa,@assembly.rsp",
            "-Wp,@preprocessor.rsp",
            "-Xlinker @link.rsp",
        ):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, "response-file"):
                policy.check_flags(option)
        with self.assertRaisesRegex(ValueError, "response-file"):
            policy.check_flags("-Wl,-rpath,@loader_path/flags.rsp")

    def test_fast_math_is_refused_for_both_compiler_interfaces(self) -> None:
        for flag in (
            "-ffast-math",
            "-Ofast",
            "-ffinite-math-only",
            "/fp:fast",
            "/FP:FAST",
            "/clang:-ffast-math",
            "-clang:-ffast-math",
            "/clang:-fno-honor-nans",
            "-CLANG:-fno-honor-nans",
            "-fno-honor-infinities",
        ):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "finite-value guards"):
                policy.check_flags(flag)
        policy.check_flags("/O2 /fp:strict /clang:-fopenmp")
        policy.check_flags("-O3 -fno-fast-math -ffp-contract=off")

    def test_combined_clang_profiles_follow_existing_optimization_policy(self) -> None:
        for prefix in ("", "/clang:", "/CLANG:", "-clang:", "-CLANG:"):
            for profile in ("fast", "aggressive"):
                flag = prefix + "-ffp-model=" + profile
                with (
                    self.subTest(flag=flag),
                    self.assertRaisesRegex(ValueError, "finite-value guards"),
                ):
                    policy.check_flags(flag)
            for profile in ("precise", "strict"):
                policy.check_flags(prefix + "-ffp-model=" + profile)

    def test_isolated_worker_cannot_inherit_openmp(self) -> None:
        for flag in (
            "/clang:-fopenmp",
            "-clang:-fopenmp",
            "-CLANG:-fopenmp",
            "/openmp:llvm",
            "-fopenmp",
        ):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "OpenMP runtime"):
                policy._check_companion_flags("_imppy_sparse_coarse_worker", flag)
