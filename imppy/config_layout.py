"""Public input names, release capabilities; no numerical runtime imports.

JSON names describe cases. Frozen Config sections describe implementation
owners. Translate only at this boundary; kernels never traverse authored
JSON.
"""

import json
import re
from collections import Counter
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from difflib import get_close_matches
from functools import lru_cache, wraps
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

if TYPE_CHECKING:
    from re import Pattern
    from typing import TypedDict

    from imppy.config import Config
    from imppy.geometry.mesh import GmshMesh

    class _Capability(TypedDict):
        id: str
        setting: str
        availability: str
        scope: str
        reason: str
        refuse_when: list[list[Any]]

    class _PublicSchema(TypedDict):
        version: int
        fields: dict[str, dict[str, str]]
        capabilities: list[_Capability]
        notes: list[str]
        unsupported_environment: list[str]
        environment_overrides: dict[str, dict[str, str]]

    _Parser = Callable[[str], bool | int | float | str]


@lru_cache(maxsize=1)
def public_schema() -> "_PublicSchema":
    """Read the shipped name map and release restrictions once per process.

    This shared metadata is read-only by convention. Callers must copy it
    before editing; per-case values belong to ConfigInput, not this table.
    """
    with Path(__file__).with_name("config_public.json").open(encoding="utf-8") as stream:
        return json.load(stream)  # type: ignore[no-any-return]  # Bundled JSON schema.


@dataclass(frozen=True, slots=True)
class PublicLayout:
    """Indexes connecting public input names to typed Config attributes.

    authored_names maps internal paths to their public spelling;
    message_names supplies the same translation for configuration errors.
    """

    fields: MappingProxyType[Any, Any]
    prefixes: frozenset
    authored_names: MappingProxyType[Any, Any]
    internal_fields: frozenset
    message_names: MappingProxyType[Any, Any]
    message_pattern: "Pattern[str]"


@lru_cache(maxsize=1)
def public_layout() -> "PublicLayout":
    fields = public_schema()["fields"]
    public_names_by_internal = {spec["internal"]: name for name, spec in fields.items()}
    if len(public_names_by_internal) != len(fields):
        raise RuntimeError("public configuration fields must have distinct internal targets")
    error_name_map = dict(public_names_by_internal)
    leaf_counts = Counter(name.rsplit(".", 1)[-1] for name in public_names_by_internal)
    for internal, public in tuple(error_name_map.items()):
        leaf = internal.rsplit(".", 1)[-1]
        if leaf_counts[leaf] == 1 and ("_" in leaf or leaf == "corner_force"):
            error_name_map[leaf] = public
    field_pattern = (
        r"(?<![\w.])(?P<field>"
        + "|".join(re.escape(old) for old in sorted(error_name_map, key=len, reverse=True))
        + r")(?![\w.])"
    )
    quoted = r"""(?<!\w)(?:'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")"""
    return PublicLayout(
        MappingProxyType(fields),
        frozenset(
            ".".join(_parts(name)[:n]) for name in fields for n in range(1, len(_parts(name)))
        ),
        MappingProxyType(public_names_by_internal),
        frozenset(tuple(spec["internal"].split(".")) for spec in fields.values()),
        MappingProxyType(error_name_map),
        re.compile(quoted + "|" + field_pattern),
    )


def environment_overrides(
    parsers: "dict[str, _Parser]",
) -> "dict[tuple[str, ...], tuple[str, _Parser]]":
    """Build override bindings from public metadata, in declared order."""
    result: dict[tuple[str, ...], tuple[str, _Parser]] = {}
    variables = set()
    for path, spec in public_schema()["environment_overrides"].items():
        variable = spec["variable"]
        if variable in variables:
            raise RuntimeError("duplicate configuration environment variable: " + variable)
        variables.add(variable)
        result[tuple(path.split("."))] = (variable, parsers[spec["parser"]])
    return result


def _parts(path: str) -> tuple[str, ...]:
    return tuple(path.split("."))


_AUTHORED_MESSAGE = "_public_input_message"


def _authored_error(
    kind: type[KeyError] | type[ValueError] | type[TypeError], message: str
) -> KeyError | TypeError | ValueError:
    """Keep authored names intact through nested config boundaries."""
    error = kind(message)
    setattr(error, _AUTHORED_MESSAGE, True)
    return error


def decode_input(document: object) -> dict[str, dict[str, Any]]:
    """Translate one authored file, preserving nulls and leaf identity.

    Array/object-valued leaves (zones and diagnostic captures) are opaque
    to this traversal. Unknown names and scalar parent sections fail
    immediately. Sharing a parent between the standard and advanced files
    is allowed; each resolved leaf may appear only once per file.
    ConfigInput also rejects duplicates across the two files.
    """
    layout = public_layout()
    fields, prefixes = layout.fields, layout.prefixes
    result: dict[str, dict[str, Any]] = {}

    def visit(value: Any, path: tuple[str, ...] = ()) -> None:
        name = ".".join(path)
        if name in fields:
            spec = fields[name]
            section, key = spec["internal"].split(".")
            if key in result.get(section, {}):
                raise _authored_error(
                    ValueError, f"duplicate configuration parameter {name} in the same input file"
                )
            if spec.get("transform") == "benchmark":
                if value not in ("none", "taylor"):
                    raise _authored_error(ValueError, f'{name} must be "none" or "taylor"')
                value = value == "taylor"
            result.setdefault(section, {})[key] = deepcopy(value)
            return
        if path and name not in prefixes:
            public = layout.authored_names.get(name)
            hint = f"; use {public!r}" if public is not None else ""
            raise _authored_error(
                KeyError,
                f"unknown public configuration parameter {name!r}{hint}; see "
                "docs/imppy/configuration_index.md",
            )
        if not isinstance(value, dict):
            raise _authored_error(TypeError, f"{name or 'configuration'} must be an object")
        for key, item in value.items():
            if key.startswith("_"):
                continue
            visit(item, (*path, key))

    visit(document)
    return result


def _value(config: "Config", path: str) -> object:
    for key in path.split("."):
        config = config[key] if isinstance(config, dict) else getattr(config, key)
    return config


def validate_public(config: "Config") -> None:
    """Apply release restrictions to JSON, environment and API inputs.

    This table supplements numerical-domain validation; it does not replace
    the constitutive, geometric or solver checks in their owning modules.
    """
    for row in public_schema()["capabilities"]:
        conditions = row.get("refuse_when", ())
        if not conditions:
            continue
        matches = []
        for path, operator, expected in conditions:
            actual = _value(config, path)
            if operator == "eq":
                matches.append(actual == expected)
            elif operator == "ne":
                matches.append(actual != expected)
            elif operator == "not_in":
                matches.append(actual not in expected)
            else:
                raise RuntimeError("invalid release capability predicate: " + operator)
        if all(matches):
            raise ValueError(row["setting"] + ": " + row["reason"])


# IMPY_* variables read outside the input pair: the reply-thread CPU pool,
# the native contact certificate audit and the build scripts' job count.
RUNTIME_ENVIRONMENT = (
    "IMPY_CONTACT_REPLY_POOL",
    "IMPY_CONTACT_FACE_RECHECK",
    "IMPY_BUILD_JOBS",
    "IMPY_METIS_PREFIX",
)


def validate_environment(
    environment: Mapping[str, str], overrides: "Mapping[tuple[str, ...], tuple[str, _Parser]]"
) -> None:
    """Refuse removed input controls and unrecognized IMPY_* variables."""
    schema = public_schema()
    for variable in schema["unsupported_environment"]:
        if variable in environment:
            raise ValueError(
                variable + " is unavailable in this public configuration; unset it before running"
            )
    admitted = public_layout().internal_fields
    for identity, (variable, _) in overrides.items():
        if variable in environment and identity not in admitted:
            raise ValueError(
                variable + " is not an authorable control in this release; "
                'see docs/imppy/configuration_reference.md, "Environment overrides"'
            )
    known = (
        {variable for variable, _ in overrides.values()}
        | set(schema["unsupported_environment"])
        | set(RUNTIME_ENVIRONMENT)
    )
    suggestable = sorted(
        {variable for identity, (variable, _) in overrides.items() if identity in admitted}
        | set(RUNTIME_ENVIRONMENT)
    )
    for variable in sorted(environment):
        if variable.startswith("IMPY_") and variable not in known:
            suffixes = {name[len("IMPY_") :]: name for name in suggestable}
            close = get_close_matches(variable[len("IMPY_") :], sorted(suffixes), n=1)
            hint = f"; did you mean {suffixes[close[0]]}?" if close else "."
            raise ValueError(
                f"{variable} is not a recognized IMPY_* variable{hint} Unset it, or see "
                'docs/imppy/configuration_reference.md, "Environment overrides"'
            )


def validate_execution(config: "Config", ranks: int) -> None:
    """Admit the configured serial or coordinator/worker communicator."""
    if config.parallel.use_mpi and ranks < 3:
        raise ValueError(
            "parallel.use_mpi=true requires at least three MPI ranks "
            "(one coordinator and at least two mesh workers)"
        )
    if ranks > 1 and not config.parallel.use_mpi:
        raise ValueError("MPI launch requires parallel.use_mpi=true or IMPY_USE_MPI=1")


def validate_output_destination(config: "Config", directory: Path | str) -> Path:
    """Prevent recursive source archives before writing output."""
    destination = Path(directory).resolve()
    if config.output.archive_sources:
        source = Path(config.provenance.src_dir).resolve()
        if destination == source or source in destination.parents:
            raise ValueError(
                "output with output.archive_sources=true must be outside the library source tree"
            )
    return destination


def validate_mesh(config: "Config", mesh: "GmshMesh | None") -> None:
    """One-point HEX/WEDGE simulations require a nonzero hourglass model.

    Linear tetrahedra have no corresponding hourglass modes. Rank-local
    detection runs inside the solver's existing collective admission phase.
    """
    validate_public(config)
    if (
        mesh is not None
        and config.model.irs_order == 0
        and config.regularization.hourglass_control == "off"
        and any(
            len(batch.cells) and batch.cell_type in ("hexahedron", "prism")
            for batch in mesh.batches
        )
    ):
        raise ValueError(
            "model.irs_order=0 on HEX8/WEDGE6 requires "
            "regularization.hourglass_control; TET4-only meshes are exempt"
        )


def public_message(message: str) -> str:
    """Use authored names in input errors; Config fields stay stable."""
    layout = public_layout()
    # Quoted values, paths and enum members belong to the input. Translate
    # the surrounding field references, never the literal supplied by a
    # caller.
    return layout.message_pattern.sub(
        lambda match: (
            layout.message_names[match["field"]] if match["field"] is not None else match[0]
        ),
        message,
    )


_Params = ParamSpec("_Params")
_Result = TypeVar("_Result")


def input_errors(function: Callable[_Params, _Result]) -> Callable[_Params, _Result]:
    """Keep exception types, reporting public names at input boundaries."""

    @wraps(function)
    def wrapped(*args: _Params.args, **kwargs: _Params.kwargs) -> _Result:
        try:
            return function(*args, **kwargs)
        except (ValueError, TypeError, KeyError) as error:
            if getattr(error, _AUTHORED_MESSAGE, False):
                raise
            message = (
                error.args[0]
                if len(error.args) == 1 and isinstance(error.args[0], str)
                else str(error)
            )
            translated = public_message(message)
            if translated == message:
                raise
            raise type(error)(translated) from error

    return wrapped
