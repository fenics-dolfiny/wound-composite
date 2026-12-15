"""Trusted, interpreter-specific native output and admission paths.

Only normal loader/setup selection uses artifact hashing. Numerical calls
keep using their already admitted kernel owners. Build provenance
deliberately uses private direct imports so a fresh build can be recorded
before public admission.
"""

import hashlib
import json
import os
import re
import sys
import sysconfig
from importlib import util
from pathlib import Path


def cache_tag() -> "str":
    tag = sys.implementation.cache_tag
    if not isinstance(tag, str) or not re.fullmatch(r"cpython-[0-9]+", tag):
        raise RuntimeError("native bundles require a supported CPython cache tag")
    return tag


def bundle_tag() -> "str":
    """Return the interpreter-specific directory of native artifacts."""
    return cache_tag()


def build_directory(root: "str | os.PathLike[str]", domain: "str") -> "Path":
    if domain not in ("contact", "constitutive", "regncontrol"):
        raise ValueError("unknown native domain")
    return Path(root) / "build" / bundle_tag() / domain


def package_directory(directory: "str | os.PathLike[str]") -> "Path":
    """Select one trusted ABI directory; no fallback when incomplete."""
    directory = Path(directory).resolve()
    selected = directory / bundle_tag()
    if os.path.lexists(selected):
        if selected.is_symlink() or not selected.is_dir():
            raise ImportError("native ABI output must be a real directory: " + str(selected))
        return selected
    # Compatibility is only for an already recorded root-layout
    # installation of THIS interpreter. An unbuilt package selects its
    # absent ABI output.
    legacy = directory / "build_manifest.json"
    if os.path.lexists(legacy):
        try:
            if legacy.is_symlink() or not legacy.is_file():
                raise ValueError("manifest must be a regular file")
            record = json.loads(legacy.read_text())
            if record["python_abi"] != sysconfig.get_config_var("SOABI"):
                raise ValueError("root-layout manifest belongs to another Python ABI")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ImportError("unqualified root native layout: " + str(directory)) from exc
        return directory
    return selected


def package_path(package_file: "str") -> "str":
    return str(package_directory(Path(package_file).resolve().parent))


def verify_native_bundle(module: "str", stamp: "str") -> "None":
    """Bind current ABI, source and binary bytes before a public load."""
    try:
        parts = module.split(".")
        if (
            len(parts) != 4
            or parts[0] != "imppy"
            or parts[2] != "cpp"
            or parts[1] not in ("contact", "constitutive", "regncontrol")
            or parts[3] != "_" + parts[1] + "_cpp"
        ):
            raise ValueError("unknown native module")
        domain = parts[1]
        spec = util.find_spec(module)
        if spec is None or spec.origin is None:
            raise ImportError("extension is absent")
        binary = Path(spec.origin)
        expected = package_directory(Path(__file__).resolve().parents[1] / domain / "cpp")
        if binary.parent.resolve() != expected:
            raise ValueError("extension belongs to another checkout or ABI directory")
        if binary.is_symlink() or not binary.is_file():
            raise ValueError("extension must be a regular file")
        record_path = binary.parent / "build_manifest.json"
        if record_path.is_symlink() or not record_path.is_file():
            raise ValueError("build manifest is absent or not regular")
        record = json.loads(record_path.read_text())
        if record["source_sha256"] != stamp:
            raise ValueError("REFUSING: stale build source identity")
        if (
            record["domain"] != domain
            or record["python_abi"] != sysconfig.get_config_var("SOABI")
            or record["binary"] != binary.name
            or record["binary_sha256"] != hashlib.sha256(binary.read_bytes()).hexdigest()
        ):
            raise ValueError("ABI/source/binary does not match its build manifest")
    except (OSError, KeyError, TypeError, ValueError, ImportError) as exc:
        raise RuntimeError(
            "Native bundle admission refused for " + module + ": " + str(exc)
        ) from exc
