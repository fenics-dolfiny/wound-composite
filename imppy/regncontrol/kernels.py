"""Rank-local Python/native mechanics selected by execution.use_cpp.

Configuration, MPI colour exchanges, history and energy transfers stay in
their own classes. Native extensions must be installed before use;
selection checks their source identity rather than compiling them. Native
entries contain no FEM operations or MPI collectives.
"""

import hashlib
import importlib
import math
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from imppy.mpi.execution import CoarseProjectionService
from imppy.regncontrol.allocation import allocation_workspace_bytes

if TYPE_CHECKING:
    from fractions import Fraction
    from typing import TypedDict, Unpack, overload

    from mpi4py.MPI import Intracomm

    from imppy.config import Config
    from imppy.fem.colour_transport import ColourGroups
    from imppy.fem.gauss_points import GpLayout, GpState
    from imppy.fem.operators import Geometry
    from imppy.regncontrol.distortion_control import _ScanPrefilter

    _F64 = npt.NDArray[np.float64]
    _I64 = npt.NDArray[np.int64]
    _Packed = tuple[_I64, _I64, _F64, _F64, _F64]
    _Row = tuple[_I64, _F64, float, float]
    _Check = tuple[bool, float, float, float]

    class ImpulseOperator(Protocol):
        """Fixed-row products shared by Python and native refinement."""

        def global_scales(self) -> _F64: ...
        def row_product(self, velocity: _F64, output: _F64) -> None: ...
        def gradient(self, velocity: _F64, output: _F64) -> None: ...
        def transpose(self, values: _F64, output: _F64) -> None: ...

    class PreparedImpulse(ImpulseOperator, Protocol):
        """Native workspace for local sweeps and the original-row check."""

        def sweep(self, group: int, velocity: _F64, lam: _F64, relaxation: float) -> None: ...
        def patch(self, velocity: _F64, lam: _F64) -> None: ...
        def check(self, velocity: _F64, lam: _F64) -> _Check: ...

    class _ScanCaches(TypedDict, total=False):
        _fixed_start: list[_ScanPrefilter | _Packed]
        _screened: list[Any]

    _RowBuilder = Callable[..., tuple["PackedImpulseRows", _I64, bool]]
    _Preflight = Callable[
        [Unpack[_Packed], _F64, float, float, float, float], tuple[bool, _F64, _F64]
    ]
    _Prepare = Callable[
        [Unpack[_Packed], _F64, _I64, int, list[_I64], _F64, _F64, float],
        PreparedImpulse,
    ]
    _Stiffness = Callable[
        [
            _F64,
            _F64,
            _F64,
            _F64,
            _I64,
            _I64,
            _F64,
            _F64,
            _F64,
            _F64,
            _F64,
            _F64,
            _F64 | npt.NDArray[np.bool_],
            _F64,
            int,
            bool,
            float,
            _F64 | None,
        ],
        _F64,
    ]


@runtime_checkable
class _NativeImpulse(Protocol):
    """Compiled operations used by the fixed-row and stiffness adapters."""

    impulse_sweep: "Callable[[Unpack[_Packed], _I64, _F64, _F64, _F64, float], None]"
    impulse_check: "Callable[[Unpack[_Packed], _F64, _F64, _F64, _F64, float], _Check]"
    impulse_preflight: "_Preflight"
    impulse_pair_sweep: "Callable[[Unpack[_Packed], _I64, _I64, int, _F64, _F64, _F64], int]"
    impulse_patch_sweep: "Callable[[Unpack[_Packed], _F64, _F64, _F64], int]"
    PreparedImpulse: "_Prepare"
    element_stiffness: "_Stiffness"


def _native_impulse(module: object) -> _NativeImpulse:
    if not isinstance(module, _NativeImpulse):
        raise RuntimeError("Incomplete regncontrol C++ extension: rebuild with make native")
    return module


_IMPULSE_RANGE_BOUND = float(2**200)

_CPP_MODULE = "imppy.regncontrol.cpp._regncontrol_cpp"
_SRC = Path(__file__).resolve().parents[1]
_CPP_COMPANIONS = (
    ("_imppy_sparse_coarse_worker", "_imppy_limit_exec") if sys.platform.startswith("linux") else ()
)
_CPP_SOURCES = (
    tuple(
        _SRC / p
        for p in (
            "cpp/_native_layout.py",
            "cpp/native_output.cmake",
            "regncontrol/cpp/__init__.py",
            "cpp/_exact_binary64.py",
            "cpp/numerics_cpp/exact_binary64.hpp",
            "regncontrol/cpp/coarse_qp.cpp",
            "regncontrol/cpp/coarse_qp.hpp",
            "regncontrol/cpp/coarse_prepare.hpp",
            "regncontrol/cpp/exact_cell.hpp",
            "regncontrol/cpp/exact_witness.hpp",
            "regncontrol/cpp/viscous_hourglass.hpp",
            "regncontrol/cpp/viscous_hourglass.cpp",
            "regncontrol/cpp/sparse_coarse_worker.cpp",
            "regncontrol/cpp/coarse_limit_exec.cpp",
            "regncontrol/cpp/sparse_coarse_math.hpp",
            "regncontrol/cpp/coarse_qp_parent.hpp",
            "regncontrol/cpp/sparse_coarse_protocol.hpp",
            "regncontrol/cpp/qp_proposal_context.hpp",
            "regncontrol/cpp/full_interior_step.hpp",
            "regncontrol/coarse_impulse.py",
            "regncontrol/allocation.py",
            "regncontrol/body_policy.py",
            "mpi/execution.py",
            "regncontrol/cpp/bindings.cpp",
            "regncontrol/cpp/CMakeLists.txt",
            "regncontrol/cpp/corner_force.hpp",
            "regncontrol/cpp/bounds.hpp",
            "regncontrol/cpp/bound_math.hpp",
            "regncontrol/bound_math.py",
            "regncontrol/cpp/distortion.hpp",
            "regncontrol/cpp/dynamics.hpp",
            "cpp/numerics_cpp/array_math.hpp",
            "cpp/numerics_cpp/pyfloat.hpp",
            "cpp/numerics_cpp/positive_mean.hpp",
            "constitutive/element_means.py",
            "regncontrol/kernels.py",
            "regncontrol/cell_impulse.py",
            "regncontrol/global_impulse.py",
            "regncontrol/distortion_control.py",
            "regncontrol/stability.py",
            "regncontrol/pgs.py",
            "fem/_exact_witness.py",
            "fem/_exact_cell.py",
            "fem/admissibility.py",
            # the Python oracle of the native geometric rows
            # (geometric_point_values) and their dispatcher
            "fem/damping.py",
            "regncontrol/hourglass.py",
            "fem/forces.py",
        )
    )
    + tuple(
        sorted(
            path for path in (_SRC / "regncontrol/cpp/piqp/include").rglob("*") if path.is_file()
        )
    )
    + tuple(_SRC / "regncontrol/cpp/piqp" / name for name in ("LICENSE", "PROVENANCE.json"))
)


@dataclass(frozen=True, slots=True)
class RegnControlKernels:
    """Rank-local geometry, integration and constraint operations.

    Python/native selectors populate the same array-level API. They do not
    perform communicator-wide ownership, acceptance or history commit;
    those decisions remain with the runtime coordinators. Optional entries
    fall back only where their individual callers explicitly provide a
    reference.
    """

    name: str
    source_sha256: str
    threads: int
    impulse_rows: Callable
    impulse_sweep: Callable
    impulse_check: Callable
    impulse_preflight: Callable
    corner_candidates: Callable
    corner_force_eval: Callable
    barrier_fields: Callable
    element_stiffness: Callable
    velocity_kick: Callable
    nodal_gradient_bound: Callable
    cell_jacobians: Callable
    impulse_pair_sweep: Callable
    impulse_patch_sweep: Callable
    prepare_impulse: Callable | None = None
    transformed_gradient_bound: Callable | None = None
    # the native mirror of imppy/fem/damping.py geometric_point_values;
    # None: the specification itself
    geometric_points: Callable | None = None
    # the element bound's MAX lanes, the native mirror of
    # stability._mass_scaled_max: (material, None, inverse) -> (lane,),
    # (material, geometric, inverse) -> (sum lane, material lane, geometric
    # lane); None: the reference
    mass_scaled_maxima: Callable | None = None
    # Rare native candidate: original eight fixed-operator arguments, plus
    # an optional ninth whitened primal seed. The native .with_dual entry
    # accepts a matched tenth dual seed; original physical-row gates govern
    # either route.
    coarse_projection: Callable | None = None
    coarse_labels: Callable | None = None
    coarse_csr_fill: Callable | None = None
    # The floating whole-cell filter remains first. These exact services
    # run only for unresolved private trials; Python kernels keep their
    # reference.
    exact_cell_positive: Callable | None = None
    exact_negative_hex_point: Callable | None = None
    # Two coefficient lanes over one mapping; second None preserves its
    # separate-call refusal.
    transformed_gradient_bound_pair: Callable | None = None
    # Pure-array current viscous law only; no material/physical history
    # here.
    hourglass_viscous_force: Callable | None = None
    hourglass_viscous_rows: Callable | None = None
    # Optional serial Python fixed-pair preparation; custom callbacks
    # decline.
    prepare_impulse_pairs: Callable | None = None
    # Optional support views scoped to one immutable serial Python
    # operator.
    prepare_impulse_sweep: Callable | None = None


@dataclass(frozen=True, slots=True)
class PackedImpulseRows(Sequence["_Row"]):
    """CSR constraint arrays; row access returns views for reference/debug.

    Construction retains the supplied arrays without copying or freezing
    them. Keep them unchanged while a fixed-row solve or its cached
    workspace uses them. Production consumes the arrays directly, without
    unpacking rows. Initial stretch builders emit GP rows before corner
    rows, in ascending point and descending singular-mode index. Adaptive
    solves can append whole-cell rows or additional stretch rows; the
    container preserves that order.
    """

    offsets: npt.NDArray[np.int64]
    vertices: npt.NDArray[np.int64]
    gradients: npt.NDArray[np.float64]
    diagonal: npt.NDArray[np.float64]
    target: npt.NDArray[np.float64]

    def __len__(self) -> int:
        return len(self.diagonal)

    if TYPE_CHECKING:

        @overload
        def __getitem__(self, k: int) -> "_Row": ...
        @overload
        def __getitem__(self, k: slice) -> "list[_Row]": ...

    def __getitem__(self, k: int | slice) -> "_Row | list[_Row]":
        if isinstance(k, slice):
            return [self[i] for i in range(*k.indices(len(self)))]
        if k < 0:
            k += len(self)
        if k < 0 or k >= len(self):
            raise IndexError(k)
        sl = slice(self.offsets[k], self.offsets[k + 1])
        return self.vertices[sl], self.gradients[sl], float(self.diagonal[k]), float(self.target[k])

    @property
    def arrays(
        self,
    ) -> "_Packed":
        return self.offsets, self.vertices, self.gradients, self.diagonal, self.target

    @classmethod
    def concatenate(cls, blocks: "list[PackedImpulseRows]") -> "PackedImpulseRows":
        blocks = [b for b in blocks if len(b)]
        if not blocks:
            return cls(
                np.zeros(1, np.int64),
                np.empty(0, np.int64),
                np.empty((0, 3)),
                np.empty(0),
                np.empty(0),
            )
        if len(blocks) == 1:
            return blocks[0]
        offsets, shift = [np.zeros(1, np.int64)], 0
        for b in blocks:
            offsets.append(b.offsets[1:] + shift)
            shift += len(b.vertices)
        return cls(
            np.concatenate(offsets),
            *(np.concatenate([b.arrays[k] for b in blocks]) for k in range(1, 5)),
        )


def cpp_source_sha256() -> str:
    return hashlib.sha256(b"".join(p.read_bytes() for p in _CPP_SOURCES)).hexdigest()


def _row_products_batch(
    packed: "_Packed",
    velocity: npt.NDArray[np.float64],
    first: int,
    last: int,
) -> npt.NDArray[np.float64] | None:
    """Independent equal-width rows, with at most 128*64 support slots."""
    offsets, vertices, gradients, _, _ = packed
    width = int(offsets[first + 1] - offsets[first])
    if (
        last - first < 8
        or not 1 <= width <= 64
        or np.any(np.diff(offsets[first : last + 1]) != width)
    ):
        return None
    return _row_products_uniform(offsets, vertices, gradients, velocity, first, last, width)


def _row_products_uniform(
    offsets: npt.NDArray[np.int64],
    vertices: npt.NDArray[np.int64],
    gradients: npt.NDArray[np.float64],
    velocity: npt.NDArray[np.float64],
    first: int,
    last: int,
    width: int,
) -> npt.NDArray[np.float64] | None:
    """Return products of an equal-width block of at most 128*64 slots."""
    a, b = offsets[first], offsets[last]
    vs = vertices[a:b].reshape(last - first, width)
    g = gradients[a:b].reshape(last - first, width, 3)
    nv = len(velocity) // 3
    with np.errstate(all="ignore"):
        terms = (g[:, :, 0] * velocity[vs] + g[:, :, 1] * velocity[vs + nv]) + g[
            :, :, 2
        ] * velocity[vs + 2 * nv]
        values = np.ascontiguousarray(terms).sum(axis=1)
    return values if np.isfinite(values).all() else None


def _row_products(
    packed: "_Packed",
    velocity: npt.NDArray[np.float64],
) -> Iterator[float]:
    """Yield read-only CSR products; keep slot sums and scalar errors."""
    offsets, vertices, gradients, diagonal, _ = packed
    nv = len(velocity) // 3
    batching = (
        len(diagonal) >= 8
        and all(
            type(a) is np.ndarray and a.dtype == dtype
            for a, dtype in (
                (offsets, np.int64),
                (vertices, np.int64),
                (gradients, np.float64),
                (velocity, np.float64),
            )
        )
        and np.geterr() == dict(divide="warn", over="warn", under="ignore", invalid="warn")
    )
    for first in range(0, len(diagonal), 128):
        last = min(first + 128, len(diagonal))
        values = None
        if batching:
            try:
                values = _row_products_batch(packed, velocity, first, last)
            except (MemoryError, ValueError, IndexError, TypeError):
                # Optional batch failure releases scratch before scalar
                # work.
                pass
        if values is not None:
            yield from values
        else:
            for row in range(first, last):
                sl = slice(offsets[row], offsets[row + 1])
                vs, g = vertices[sl], gradients[sl]
                yield float(
                    (
                        (g[:, 0] * velocity[vs] + g[:, 1] * velocity[vs + nv])
                        + g[:, 2] * velocity[vs + 2 * nv]
                    ).sum()
                )


def python_global_impulse_workspace(
    packed: "_Packed",
    inverse: npt.NDArray[np.float64],
) -> "_PythonGlobalImpulseWorkspace":
    """Build reference original-row operations, only after the fast solve.

    Own the same fixed operator as PreparedImpulse. No MPI or history lives
    here; the host owns global iteration and its preallocated mutable
    vectors.
    """
    return _PythonGlobalImpulseWorkspace(packed, inverse)


class _PythonGlobalImpulseWorkspace:
    def __init__(
        self,
        packed: "_Packed",
        inverse: npt.ArrayLike,
    ) -> None:
        off, vertices, gradients, diagonal, target = packed
        self._packed: _Packed = (
            np.array(off, dtype=np.int64, order="C", copy=True),
            np.array(vertices, dtype=np.int64, order="C", copy=True),
            np.array(gradients, dtype=np.float64, order="C", copy=True),
            np.array(diagonal, dtype=np.float64, order="C", copy=True),
            np.array(target, dtype=np.float64, order="C", copy=True),
        )
        self._inverse = np.array(inverse, dtype=np.float64, order="C", copy=True)
        off, vertices, gradients, diagonal, target = self._packed
        if (
            self._inverse.ndim != 1
            or len(self._inverse) % 3
            or diagonal.ndim != 1
            or off.shape != (len(diagonal) + 1,)
            or vertices.ndim != 1
            or gradients.shape != (len(vertices), 3)
            or target.shape != diagonal.shape
            or off[0] != 0
            or off[-1] != len(vertices)
            or np.any(off < 0)
            or np.any(off > len(vertices))
            or np.any(np.diff(off) < 0)
            or np.any(vertices < 0)
            or np.any(vertices >= len(self._inverse) // 3)
            or not all(np.isfinite(a).all() for a in (gradients, diagonal, target, self._inverse))
            or np.any(diagonal <= 0.0)
            or np.any(self._inverse < 0.0)
        ):
            raise ValueError("invalid global impulse operator")
        for array in (*self._packed, self._inverse):
            array.flags.writeable = False

    @staticmethod
    def _buffers(
        values: npt.NDArray[np.float64],
        output: npt.NDArray[np.float64],
        n_input: int,
        n_output: int,
    ) -> None:
        for array, size in ((values, n_input), (output, n_output)):
            if (
                not isinstance(array, np.ndarray)
                or array.dtype != np.float64
                or array.shape != (size,)
                or not array.flags.c_contiguous
                or not array.flags.aligned
            ):
                raise ValueError("global impulse operations need aligned C-order float64 vectors")
        if not output.flags.writeable or np.shares_memory(values, output):
            raise ValueError("global impulse output must be writable and disjoint")

    def global_scales(self) -> npt.NDArray[np.float64]:
        return np.array([math.sqrt(value) for value in self._packed[3]])

    def row_product(
        self, velocity: npt.NDArray[np.float64], output: npt.NDArray[np.float64]
    ) -> None:
        self._buffers(velocity, output, len(self._inverse), len(self._packed[3]))
        for row, value in enumerate(_row_products(self._packed, velocity)):
            output[row] = value

    def gradient(self, velocity: npt.NDArray[np.float64], output: npt.NDArray[np.float64]) -> None:
        diagonal, target = self._packed[3:]
        self._buffers(velocity, output, len(self._inverse), len(diagonal))
        for row, value in enumerate(_row_products(self._packed, velocity)):
            output[row] = value - target[row]

    def transpose(self, values: npt.NDArray[np.float64], output: npt.NDArray[np.float64]) -> None:
        off, vertices, gradients, diagonal, _ = self._packed
        self._buffers(values, output, len(diagonal), len(self._inverse))
        output.fill(0.0)
        nv = len(output) // 3
        for row, value in enumerate(values):
            for c in range(3):
                for a in range(off[row], off[row + 1]):
                    output[vertices[a] + c * nv] += value * gradients[a, c]


def pack_impulse_rows(
    rows: (
        "PackedImpulseRows | list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], "
        "float, float]]"
    ),
) -> "_Packed":
    """Pack CSR supports once per solve, reused by every colour/sweep."""
    if isinstance(rows, PackedImpulseRows):
        return rows.arrays
    # Build prefix sums directly in their owned output buffer.
    counts = [len(r[0]) for r in rows]
    offsets = np.empty(len(counts) + 1, np.int64)
    offsets[0] = 0
    np.cumsum(counts, dtype=np.int64, out=offsets[1:])
    del counts
    vertices = (
        np.concatenate([r[0] for r in rows]).astype(np.int64) if rows else np.empty(0, np.int64)
    )
    gradients = np.concatenate([r[1] for r in rows]) if rows else np.empty((0, 3))
    return (
        offsets,
        vertices,
        np.ascontiguousarray(gradients),
        np.asarray([r[2] for r in rows]),
        np.asarray([r[3] for r in rows]),
    )


def _corner_candidates(
    displacement: npt.NDArray[np.float64],
    grad: npt.NDArray[np.float64],
    vertices: npt.NDArray[np.int64],
    counts: npt.NDArray[np.int64],
    elements: npt.NDArray[np.int64],
    active: float,
) -> tuple[
    npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]
]:
    """Conservative screening of the exact represented-input corner map.

    Returns selected-element slots, corner slots, F and det(F), in np.where
    order. The inexpensive omission proof encloses the nodal contraction,
    determinant and Frobenius norm outward; uncertain/nonfinite corners
    reach the existing SVD. Returned F/det retain the existing NumPy
    arithmetic.
    """
    nv = len(displacement) // 3
    ev = vertices[elements]
    ue = np.stack([displacement[ev + c * nv] for c in range(3)], axis=2)
    with np.errstate(all="ignore"):
        fc = np.einsum("eai,ecaj->ecij", ue, grad[elements]) + np.eye(3)
        det = np.full(fc.shape[:2], np.nan)
        finite = np.all(np.isfinite(fc), axis=(-2, -1))
        det[finite] = np.linalg.det(fc[finite])
        need = ~_corner_skip_interval(ue, grad[elements], active)
    need &= np.arange(grad.shape[1])[None, :] < counts[elements, None]
    ei, ci = np.where(need)
    return ei, ci, fc[ei, ci], det[ei, ci]


def _corner_skip_interval(
    displacement: npt.NDArray[np.float64], gradients: npt.NDArray[np.float64], active: float
) -> npt.NDArray[np.bool_]:
    """Positive lower bound 2det(F)/||F||²; strictly-above skips only.

    Each binary operation is enlarged by one adjacent representable number.
    This encloses round-to-nearest and directed IEEE operations with
    gradual underflow. Flush/denorm-zero arithmetic cannot support that
    proof and therefore screens nothing. No hardware rounding mode is
    changed.
    """
    shape = gradients.shape[:2]
    tiny = np.float64(float.fromhex("0x1p-1022"))
    half = tiny * np.float64(0.5)
    if not (half > 0.0 and half * np.float64(2.0) == tiny):
        return np.zeros(shape, bool)

    def add(
        a: tuple[npt.NDArray[np.float64], ...], b: tuple[npt.NDArray[np.float64], ...]
    ) -> tuple[npt.NDArray[np.float64], ...]:
        return np.nextafter(a[0] + b[0], -np.inf), np.nextafter(a[1] + b[1], np.inf)

    def sub(
        a: tuple[npt.NDArray[np.float64], ...], b: tuple[npt.NDArray[np.float64], ...]
    ) -> tuple[npt.NDArray[np.float64], ...]:
        return np.nextafter(a[0] - b[1], -np.inf), np.nextafter(a[1] - b[0], np.inf)

    def mul(
        a: tuple[npt.NDArray[np.float64], ...], b: tuple[npt.NDArray[np.float64], ...]
    ) -> tuple[npt.NDArray[np.float64], ...]:
        products = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
        return (
            np.nextafter(np.minimum.reduce(products), -np.inf),
            np.nextafter(np.maximum.reduce(products), np.inf),
        )

    lo, hi = np.zeros((*shape, 3, 3)), np.zeros((*shape, 3, 3))
    for node in range(displacement.shape[1]):
        product = displacement[:, None, node, :, None] * gradients[:, :, node, None, :]
        lo = np.nextafter(lo + np.nextafter(product, -np.inf), -np.inf)
        hi = np.nextafter(hi + np.nextafter(product, np.inf), np.inf)
    identity = np.eye(3)
    lo, hi = np.nextafter(lo + identity, -np.inf), np.nextafter(hi + identity, np.inf)

    def entry(i: int, j: int) -> tuple[npt.NDArray[np.float64], ...]:
        return lo[..., i, j], hi[..., i, j]

    # Keep the same operation order as the C++ interval implementation.
    first = mul(entry(0, 0), sub(mul(entry(1, 1), entry(2, 2)), mul(entry(1, 2), entry(2, 1))))
    second = mul(entry(0, 1), sub(mul(entry(1, 0), entry(2, 2)), mul(entry(1, 2), entry(2, 0))))
    third = mul(entry(0, 2), sub(mul(entry(1, 0), entry(2, 1)), mul(entry(1, 1), entry(2, 0))))
    determinant = add(sub(first, second), third)
    norm_upper = np.zeros(shape)
    for i in range(3):
        for j in range(3):
            bound = np.maximum(np.abs(lo[..., i, j]), np.abs(hi[..., i, j]))
            square = np.nextafter(bound * bound, np.inf)
            norm_upper = np.nextafter(norm_upper + square, np.inf)
    lower = np.nextafter(2.0 * determinant[0] / np.maximum(norm_upper, 1e-30), -np.inf)
    finite = (
        np.all(np.isfinite(lo) & np.isfinite(hi), axis=(-2, -1))
        & np.isfinite(determinant[0])
        & np.isfinite(determinant[1])
        & np.isfinite(norm_upper)
        & np.isfinite(lower)
    )
    mask: npt.NDArray[np.bool_] = finite & (determinant[0] > 0.0) & (lower > active)
    return mask


def _preflight_batched(
    packed: "_Packed",
    velocity: npt.NDArray[np.float64],
    dt: float,
    stretch_atol: float,
    fe_factor: float,
    eps: float,
) -> tuple[bool, npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
    """Run the finite success path; None keeps scalar failure order.

    Products and absolute-term sums retain the scalar association. Scratch
    covers at most 128 rows of 64 slots; only the two output arrays span
    rows.
    """
    offsets, vertices, gradients, diagonal, target = packed
    if (
        np.geterr() != dict(divide="warn", over="warn", under="ignore", invalid="warn")
        or not all(
            type(a) is np.ndarray and a.dtype == dtype and a.flags.c_contiguous
            for a, dtype in (
                (offsets, np.int64),
                (vertices, np.int64),
                (gradients, np.float64),
                (diagonal, np.float64),
                (target, np.float64),
                (velocity, np.float64),
            )
        )
        or any(
            type(value) not in (int, float, np.float64)
            for value in (dt, stretch_atol, fe_factor, eps)
        )
        or any(a.ndim != 1 for a in (offsets, vertices, diagonal, target, velocity))
        or offsets.shape != (len(diagonal) + 1,)
        or target.shape != diagonal.shape
        or gradients.shape != (len(vertices), 3)
        or len(velocity) % 3
        or len(diagonal) < 8
        or offsets[0] != 0
        or offsets[-1] != len(vertices)
        or vertices.min(initial=0) < 0
        or vertices.max(initial=0) >= len(velocity) // 3
    ):
        return None
    count = len(diagonal)
    width = int(offsets[1])
    nv = len(velocity) // 3
    if not 1 <= width <= 64 or any(
        np.any(np.diff(offsets[first : min(first + 128, count) + 1]) != width)
        for first in range(0, count, 128)
    ):
        return None
    with np.errstate(all="ignore"):
        factor = fe_factor * eps
        floor = stretch_atol / max(dt, 1e-300)
    if not np.isfinite(factor) or not np.isfinite(floor):
        return None
    ap, al = np.empty(count), np.empty(count)
    for first in range(0, count, 128):
        last = min(first + 128, count)
        a, b = offsets[first], offsets[last]
        if (
            not np.isfinite(diagonal[first:last]).all()
            or np.any(diagonal[first:last] <= 0.0)
            or not np.isfinite(target[first:last]).all()
        ):
            return None
        vs = vertices[a:b].reshape(last - first, width)
        g = gradients[a:b].reshape(last - first, width, 3)
        with np.errstate(all="ignore"):
            x = g[:, :, 0] * velocity[vs]
            y = g[:, :, 1] * velocity[vs + nv]
            z = g[:, :, 2] * velocity[vs + 2 * nv]
            rate = ((x + y) + z).sum(axis=1)
            magnitude = ((np.abs(x) + np.abs(y)) + np.abs(z)).sum(axis=1)
            allowance = factor * magnitude
            ap[first:last] = floor + allowance
            al[first:last] = ap[first:last] / diagonal[first:last]
        if (
            not np.isfinite(rate).all()
            or not np.isfinite(magnitude).all()
            or not np.isfinite(ap[first:last]).all()
            or not np.isfinite(al[first:last]).all()
        ):
            return None
    return True, ap, al


def _preflight(
    packed: "_Packed",
    velocity: npt.NDArray[np.float64],
    dt: float,
    stretch_atol: float,
    fe_factor: float,
    eps: float,
) -> tuple[bool, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return per-row rate/multiplier tolerances before any mutation."""
    if (
        type(packed) in (tuple, list)
        and len(packed) == 5
        and type(packed[3]) is np.ndarray
        and packed[3].size >= 8
    ):
        try:
            checked = _preflight_batched(packed, velocity, dt, stretch_atol, fe_factor, eps)
        except (MemoryError, ValueError, TypeError, IndexError, OverflowError):
            checked = None
        if checked is not None:
            return checked
    rows = PackedImpulseRows(*packed)
    nv = len(velocity) // 3
    al: list[float]
    ap: list[float]
    ap, al = [], []
    for vs, ga, D, cd in rows:
        if not (np.isfinite(D) and D > 0.0):
            return False, np.asarray(ap), np.asarray(al)
        terms = [ga[:, c] * velocity[vs + c * nv] for c in range(3)]
        gv = float((terms[0] + terms[1] + terms[2]).sum())
        if not np.isfinite(gv) or not np.isfinite(cd):
            return False, np.asarray(ap), np.asarray(al)
        fe = fe_factor * eps * float((np.abs(terms[0]) + np.abs(terms[1]) + np.abs(terms[2])).sum())
        bound = stretch_atol / max(dt, 1e-300) + fe
        ap.append(bound)
        al.append(bound / D)
    return True, np.asarray(ap), np.asarray(al)


def _screen_self_test(ext: ModuleType) -> None:
    """Qualify omission against exact dyadic arithmetic, not BLAS bits."""
    from fractions import Fraction as Q

    def exact_map(
        u: npt.NDArray[np.float64],
        g: npt.NDArray[np.float64],
        v: npt.NDArray[np.int64],
        e: np.int64,
        c: int,
    ) -> "list[list[Fraction]]":
        n = len(u) // 3
        return [
            [
                Q(i == j)
                + sum(
                    (
                        Q(float(u[int(a) + i * n])) * Q(float(g[e, c, k, j]))
                        for k, a in enumerate(v[e])
                    ),
                    Q(0),
                )
                for j in range(3)
            ]
            for i in range(3)
        ]

    def determinant(f: "list[list[Fraction]]") -> "Fraction":
        return (
            f[0][0] * (f[1][1] * f[2][2] - f[1][2] * f[2][1])
            - f[0][1] * (f[1][0] * f[2][2] - f[1][2] * f[2][0])
            + f[0][2] * (f[1][0] * f[2][1] - f[1][1] * f[2][0])
        )

    def positive_above(f: "list[list[Fraction]]", threshold: float) -> bool:
        # Sylvester's criterion on the EXACT represented-input F.T*F-t**2 I
        # is equivalent to sigma_min(F)>t. A stronger provider certificate
        # need not reproduce the 2det(F)/||F||**2 lower bound.
        if not np.isfinite(threshold) or threshold < 0.0 or determinant(f) <= 0:
            return False
        square = Q(float(threshold)) ** 2
        gram = [
            [
                sum((f[k][i] * f[k][j] for k in range(3)), Q(0)) - (square if i == j else 0)
                for j in range(3)
            ]
            for i in range(3)
        ]
        return (
            gram[0][0] > 0
            and gram[0][0] * gram[1][1] - gram[0][1] ** 2 > 0
            and determinant(gram) > 0
        )

    def check(
        args: tuple[
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.int64],
            npt.NDArray[np.int64],
            npt.NDArray[np.int64],
            float,
        ],
        result: tuple[
            npt.NDArray[np.int64],
            npt.NDArray[np.int64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
        ],
    ) -> None:
        u, g, v, cnt, els, threshold = args
        es, cs, matrices, determinants = result
        keys = list(zip(map(int, es), map(int, cs)))
        valid = {(slot, c) for slot, e in enumerate(els) for c in range(int(cnt[e]))}
        if (
            es.dtype != np.int64
            or cs.dtype != np.int64
            or matrices.dtype != np.float64
            or determinants.dtype != np.float64
            or es.shape != (len(keys),)
            or cs.shape != (len(keys),)
            or keys != sorted(set(keys))
            or not set(keys) <= valid
            or matrices.shape != (len(keys), 3, 3)
            or determinants.shape != (len(keys),)
        ):
            raise RuntimeError("invalid mechanics corner-screen layout")
        present = {key: index for index, key in enumerate(keys)}
        for slot, element in enumerate(els):
            for corner in range(int(cnt[element])):
                key = slot, corner
                inputs_finite = np.all(
                    np.isfinite(u[v[element, None] + np.arange(3)[:, None] * (len(u) // 3)])
                ) and np.all(np.isfinite(g[element, corner]))
                if not inputs_finite:
                    if key not in present:
                        raise RuntimeError("nonfinite corner screened out")
                    continue
                f = exact_map(u, g, v, element, corner)
                if key not in present:
                    if not positive_above(f, threshold):
                        raise RuntimeError(
                            "mechanics corner omitted without exact positive singular-value proof"
                        )
                    continue
                index = present[key]
                matrix = matrices[index]
                gamma = Q(4 * len(v[element]) + 4) * Q(2) ** -52
                n = len(u) // 3
                for i in range(3):
                    for j in range(3):
                        scale = Q(i == j) + sum(
                            (
                                abs(
                                    Q(float(u[int(a) + i * n])) * Q(float(g[element, corner, k, j]))
                                )
                                for k, a in enumerate(v[element])
                            ),
                            Q(0),
                        )
                        allowance = gamma * scale + Q(32) * Q(
                            float.fromhex("0x0.0000000000001p-1022")
                        )
                        if not np.isfinite(matrix[i, j]):
                            if abs(f[i][j]) <= Q(np.finfo(float).max):
                                raise RuntimeError("representable corner tensor became nonfinite")
                        elif abs(Q(float(matrix[i, j])) - f[i][j]) > allowance:
                            raise RuntimeError("corner tensor exceeds contraction rounding bound")
                if np.all(np.isfinite(matrix)):
                    represented = [[Q(float(x)) for x in row] for row in matrix]
                    terms = [
                        represented[0][j] * represented[1][k] * represented[2][m]
                        for j, k, m in (
                            (0, 1, 2),
                            (1, 2, 0),
                            (2, 0, 1),
                            (2, 1, 0),
                            (1, 0, 2),
                            (0, 2, 1),
                        )
                    ]
                    exact = determinant(represented)
                    allowance = Q(128) * Q(2) ** -52 * sum(map(abs, terms), Q(0)) + Q(128) * Q(
                        float.fromhex("0x0.0000000000001p-1022")
                    )
                    if (
                        not np.isfinite(determinants[index])
                        or abs(Q(float(determinants[index])) - exact) > allowance
                    ):
                        raise RuntimeError("corner determinant exceeds arithmetic rounding bound")

    grad = np.random.default_rng(673).normal(size=(12, 1, 3, 3))
    vertices = np.tile(np.arange(3, dtype=np.int64), (12, 1))
    counts = np.ones(12, np.int64)
    displacement = np.eye(3).T.ravel()
    F = grad[:, 0] + np.eye(3)
    det = np.linalg.det(F)
    fro2 = np.einsum("ecij,ecij->ec", F[:, None], F[:, None])[:, 0]
    for i, bound in enumerate(2.0 * np.abs(det) / np.maximum(fro2, 1e-30)):
        for active in (np.nextafter(bound, -np.inf), bound, np.nextafter(bound, np.inf)):
            args = displacement, grad, vertices, counts, np.array([i], np.int64), active
            check(args, _corner_candidates(*args))
            check(args, ext.corner_candidates(*args))
    # True singular-value equality is exactly representable: F=.75 I. The
    # norm-based sufficient bound equals 0.5, not the singular-value
    # boundary.
    equal = np.zeros((1, 1, 3, 3))
    equal[0, 0] = -0.25 * np.eye(3)
    args = displacement, equal, vertices[:1], counts[:1], np.array([0], np.int64), 0.75
    for result in (_corner_candidates(*args), ext.corner_candidates(*args)):
        check(args, result)
    # Conservative extra retention is numerically valid. Its cost belongs
    # to performance qualification, rather than a frozen omission-count
    # oracle.
    args = (
        displacement,
        np.zeros_like(equal),
        vertices[:1],
        counts[:1],
        np.array([0], np.int64),
        0.1,
    )
    for result in (_corner_candidates(*args), ext.corner_candidates(*args)):
        check(args, result)


def _sweep_component_offsets(
    packed: "_Packed",
    group: list[int] | range | npt.NDArray[np.int64],
    velocity: npt.NDArray[np.float64],
    minv: npt.NDArray[np.float64],
    lam: npt.NDArray[np.float64],
) -> npt.NDArray[np.int64] | None:
    """Return an optional gather layout for bounded independent components.

    Strict floating-point modes and unusual buffers use the scalar sweep.
    Reductions inspect bounds without allocating field-sized temporaries.
    """
    offsets, vertices, gradients, diagonal, target = packed
    nv = len(velocity) // 3
    # With fields and each dl bounded by 2**200, at most 2**31 updates keep
    # velocity below 2**632. A <=64-slot product stays below 2**840, so
    # fusing independent components cannot introduce an overflow warning.
    limit = _IMPULSE_RANGE_BOUND
    eligible = (
        (
            type(group) is range
            or (
                type(group) is np.ndarray
                and group.dtype == np.int64
                and group.ndim == 1
                and group.flags.c_contiguous
            )
        )
        and 8 <= len(group) <= 2**31
        and np.geterr() == dict(divide="warn", over="warn", under="ignore", invalid="warn")
        and all(
            type(a) is np.ndarray and a.dtype == dtype and a.flags.c_contiguous
            for a, dtype in (
                (offsets, np.int64),
                (vertices, np.int64),
                (gradients, np.float64),
                (diagonal, np.float64),
                (target, np.float64),
                (velocity, np.float64),
                (minv, np.float64),
                (lam, np.float64),
            )
        )
        and all(a.ndim == 1 for a in (velocity, minv, lam, vertices, offsets, diagonal, target))
        and minv.shape == velocity.shape
        and len(velocity) == 3 * nv
        and offsets.shape == (len(lam) + 1,)
        and diagonal.shape == target.shape == lam.shape
        and gradients.shape == (len(vertices), 3)
        # Bound whole-field scans relative to the selected row work.
        and len(diagonal) <= 2 * len(group)
        and len(velocity) <= 24 * len(vertices)
        and velocity.flags.writeable
        and lam.flags.writeable
        and not np.may_share_memory(velocity, lam)
        and not any(
            np.may_share_memory(output, value)
            for output in (velocity, lam)
            for value in (*packed, minv, *((group,) if type(group) is np.ndarray else ()))
        )
        and vertices.min(initial=0) >= 0
        and vertices.max(initial=0) < nv
        and all(
            a.min(initial=0.0) >= -limit and a.max(initial=0.0) <= limit
            for a in (velocity, gradients, minv)
        )
    )
    return np.arange(3)[:, None] * nv if eligible else None


def _sweep(
    packed: "_Packed",
    group: list[int] | range | npt.NDArray[np.int64],
    velocity: npt.NDArray[np.float64],
    minv: npt.NDArray[np.float64],
    lam: npt.NDArray[np.float64],
    relaxation: float = 1.0,
    *,
    _rows: tuple[
        tuple[
            npt.NDArray[np.int64],
            npt.NDArray[np.float64],
            npt.NDArray[np.int64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
        ],
        ...,
    ]
    | None = None,
) -> None:
    if not np.isfinite(relaxation) or not 0.0 < relaxation < 2.0:
        raise ValueError("invalid DC relaxation")
    offsets, vertices, gradients, diagonal, target = packed
    nv = len(velocity) // 3
    try:
        component_offsets = (
            _sweep_component_offsets(
                (offsets, vertices, gradients, diagonal, target), group, velocity, minv, lam
            )
            if type(relaxation) in (int, float, np.float64)
            else None
        )
    except (MemoryError, OverflowError):
        component_offsets = None
    fuse = component_offsets is not None
    if not fuse:
        _rows = None
    # Live buffer reads produce Python floats without copying coefficients.
    scalar_views = None
    if fuse:
        try:
            scalar_views = (
                memoryview(lam),
                memoryview(target),
                memoryview(diagonal),
                float(relaxation),
            )
        except (MemoryError, TypeError, ValueError, BufferError):
            pass
    indices: _I64 | tuple[_I64, _I64, _I64]
    for ordinal, k in enumerate(group):
        if _rows is None:
            sl = slice(offsets[k], offsets[k + 1])
            vs, ga = vertices[sl], gradients[sl]
        else:
            vs, ga, indices, transposed, inverse = _rows[ordinal]
        # Fixed row supports serve both the product and the component
        # updates.
        batched = fuse and 0 < len(vs) <= 64
        if batched and component_offsets is not None:
            try:
                if _rows is None:
                    indices = vs + component_offsets
                    transposed = ga.T
                row_velocity = velocity[indices]
                products = np.multiply(transposed, row_velocity, order="C")
                gv = float(((products[0] + products[1]) + products[2]).sum())
            except MemoryError:
                batched = fuse = False
                _rows = None
                row_velocity = None
                scalar_views = None
        if not batched:
            indices = vs, vs + nv, vs + 2 * nv
            gv = float(
                (
                    ga[:, 0] * velocity[indices[0]]
                    + ga[:, 1] * velocity[indices[1]]
                    + ga[:, 2] * velocity[indices[2]]
                ).sum()
            )
        scalar_done = False
        if scalar_views is not None and batched:
            try:
                previous = scalar_views[0][k]
                trial = previous + scalar_views[3] * (
                    (scalar_views[1][k] - gv) / scalar_views[2][k]
                )
                new = max(0.0, trial)
                dl = new - previous
            except (ArithmeticError, MemoryError, IndexError, NotImplementedError):
                pass
            else:
                scalar_done = math.isfinite(trial) and math.isfinite(dl)
        if not scalar_done:
            # Scalar arithmetic can call handlers that change policy/live
            # state. Resume original component writes before invoking those
            # handlers.
            scalar_views = None
            fuse = batched = False
            _rows = row_velocity = None
            trial = lam[k] + relaxation * ((target[k] - gv) / diagonal[k])
            new = max(0.0, trial)
            dl = new - lam[k]
        if dl != 0.0:
            lam[k] = new
            if batched and abs(dl) <= _IMPULSE_RANGE_BOUND:
                try:
                    inverse = minv[indices] if _rows is None else inverse
                    # A nonfinite trial can warn through a handler that
                    # edits v.
                    if not math.isfinite(trial):
                        row_velocity = velocity[indices]
                    # Advanced indexing owns this buffer; publication stays
                    # last.
                    row_velocity += (dl * transposed) * inverse
                except MemoryError:
                    fuse = False
                else:
                    velocity[indices] = row_velocity
                    continue
            # An out-of-bound scalar update invalidates subsequent bounds.
            fuse = False
            _rows = None
            row_velocity = None
            scalar_views = None
            for c, dofs in enumerate(indices):
                velocity[dofs] += dl * ga[:, c] * minv[dofs]


def _check_batched(
    packed: "_Packed",
    velocity: npt.NDArray[np.float64],
    lam: npt.NDArray[np.float64],
    atol_lam: npt.NDArray[np.float64],
    atol_phi: npt.NDArray[np.float64],
    rtol: float,
) -> "_Check | None":
    """Check bounded independent row gates; None keeps scalar errors."""
    from imppy.regncontrol.pgs import _pgs_rows_ok

    offsets, vertices, gradients, diagonal, target = packed
    count = len(diagonal)
    if (
        count < 8
        or 0 < count % 128 < 8
        or np.geterr() != dict(divide="warn", over="warn", under="ignore", invalid="warn")
        or not all(
            type(a) is np.ndarray and a.dtype == dtype
            for a, dtype in (
                (offsets, np.int64),
                (vertices, np.int64),
                (gradients, np.float64),
                (diagonal, np.float64),
                (target, np.float64),
                (velocity, np.float64),
                (lam, np.float64),
                (atol_lam, np.float64),
                (atol_phi, np.float64),
            )
        )
    ):
        return None
    if (
        offsets.shape != (count + 1,)
        or vertices.ndim != 1
        or gradients.shape != (len(vertices), 3)
        or velocity.ndim != 1
        or any(a.shape != (count,) for a in (diagonal, target, lam, atol_lam, atol_phi))
    ):
        return None
    # Decline mixed blocks before any prefix work would need to be
    # repeated.
    with np.errstate(all="ignore"):
        for first in range(0, count, 128):
            last = min(first + 128, count)
            width = int(offsets[first + 1] - offsets[first])
            if not 1 <= width <= 64 or np.any(np.diff(offsets[first : last + 1]) != width):
                return None
    ok, primal, comp, residual = True, 0.0, 0.0, 0.0
    for first in range(0, count, 128):
        last = min(first + 128, count)
        if type(packed) in (tuple, list):
            width = int(offsets[first + 1] - offsets[first])
            products = _row_products_uniform(
                offsets, vertices, gradients, velocity, first, last, width
            )
        else:
            products = _row_products_batch(packed, velocity, first, last)
        if products is None:
            return None
        with np.errstate(all="ignore"):
            phi = products - target[first:last]
        checked = _pgs_rows_ok(
            lam[first:last],
            phi,
            diagonal[first:last],
            atol_lam[first:last],
            atol_phi[first:last],
            rtol=rtol,
        )
        if checked is None:
            return None
        good, row_residual, _ = checked
        with np.errstate(all="ignore"):
            work = np.abs(lam[first:last] * phi)
        if not np.isfinite(work).all():
            return None
        ok &= bool(np.all(good))
        primal, comp = max(primal, np.max(-phi)), max(comp, np.max(work))
        residual = max(residual, np.max(row_residual))
    return bool(ok), primal, comp, residual


def _check(
    packed: "_Packed",
    velocity: npt.NDArray[np.float64],
    lam: npt.NDArray[np.float64],
    atol_lam: npt.NDArray[np.float64],
    atol_phi: npt.NDArray[np.float64],
    rtol: float,
) -> tuple[bool, float, float, float]:
    from imppy.regncontrol.pgs import pgs_row_ok

    if len(packed[3]) >= 8:
        try:
            checked = _check_batched(packed, velocity, lam, atol_lam, atol_phi, rtol)
        except (MemoryError, ValueError, TypeError, IndexError):
            checked = None
        if checked is not None:
            return checked
    offsets, vertices, gradients, diagonal, target = packed
    # Keep tiny operators inline: a generator costs more than their
    # gathers.
    products = _row_products(packed, velocity) if len(diagonal) >= 8 else None
    nv = len(velocity) // 3
    ok, primal, comp, residual = True, 0.0, 0.0, 0.0
    for k in range(len(diagonal)):
        if products is None:
            sl = slice(offsets[k], offsets[k + 1])
            vs, g = vertices[sl], gradients[sl]
            phi = (
                float(
                    (
                        (g[:, 0] * velocity[vs] + g[:, 1] * velocity[vs + nv])
                        + g[:, 2] * velocity[vs + 2 * nv]
                    ).sum()
                )
                - target[k]
            )
        else:
            phi = next(products) - target[k]
        good, res, _ = pgs_row_ok(lam[k], phi, diagonal[k], atol_lam[k], atol_phi[k], rtol=rtol)
        ok &= good and np.isfinite(phi)
        residual = max(residual, res)
        if np.isfinite(phi):
            primal, comp = max(primal, -phi), max(comp, abs(lam[k] * phi))
    return bool(ok), primal, comp, residual


def _velocity_kick(
    velocity: npt.NDArray[np.float64],
    acceleration: npt.NDArray[np.float64],
    free: npt.NDArray[np.bool_],
    factor: float,
) -> None:
    """Apply the original masked NumPy half-step update, checking storage.

    Mutable velocity and read-only acceleration/free mask must be C-order
    arrays with equal 1-D shape. No implicit mutable copies or input
    aliases. Constraint zeroing and arithmetic order are the driver's
    original ones.
    """
    for a, dtype in ((velocity, np.float64), (acceleration, np.float64), (free, np.bool_)):
        if (
            not isinstance(a, np.ndarray)
            or a.dtype != dtype
            or a.ndim != 1
            or not a.flags.c_contiguous
        ):
            raise ValueError("velocity kick needs C-order float64 vectors and a bool mask")
    if (
        not velocity.flags.writeable
        or acceleration.shape != velocity.shape
        or free.shape != velocity.shape
    ):
        raise ValueError("velocity kick shape/writability mismatch")
    if np.shares_memory(velocity, acceleration) or np.shares_memory(velocity, free):
        raise ValueError("velocity must not overlap acceleration or free mask")
    dv = factor * acceleration
    velocity[free] += dv[free]
    velocity[~free] = 0.0


def _prepare_python_pairs(
    callbacks: tuple[Callable[..., Any], ...],
    bundle: "RegnControlKernels",
    packed: "_Packed",
    group: npt.NDArray[np.int64] | range,
    owners: npt.NDArray[np.int64],
    base_count: int,
    minv: npt.NDArray[np.float64],
    nv: int,
) -> Callable[..., Any] | None:
    """Keep replacements/wrappers on their original streaming callbacks."""
    actual = (
        bundle.impulse_sweep,
        bundle.impulse_check,
        bundle.impulse_pair_sweep,
        bundle.impulse_patch_sweep,
    )
    if (
        bundle.name != "python"
        or bundle.coarse_projection is not None
        or any(a is not b for a, b in zip(actual, callbacks))
    ):
        return None
    from imppy.regncontrol.pgs import _prepare_impulse_pairs

    return _prepare_impulse_pairs(packed, group, owners, base_count, minv, nv)


def _prepare_python_sweep(
    callbacks: tuple[Callable[..., Any], ...],
    bundle: "RegnControlKernels",
    packed: "_Packed",
    group: range,
    minv: npt.NDArray[np.float64],
    velocity: npt.NDArray[np.float64],
    lam: npt.NDArray[np.float64],
) -> Callable[..., Any] | None:
    """Cache serial-operator row layouts/masses, never trial state.

    At most 8,192 row records and 131,072 support slots bound indices plus
    gathered inverse masses to 6 MiB; gradient transposes are views. The
    fixed masses belong to this solve only. Every sweep checks live storage
    and bounds; custom callbacks and scalar factors retain their ordinary
    row traversal.
    """
    actual = (
        bundle.impulse_sweep,
        bundle.impulse_check,
        bundle.impulse_pair_sweep,
        bundle.impulse_patch_sweep,
    )
    if (
        bundle.name != "python"
        or bundle.coarse_projection is not None
        or any(a is not b for a, b in zip(actual, callbacks))
        or type(group) is not range
        or type(packed) not in (tuple, list)
    ):
        return None
    try:
        if not 8 <= len(group) <= 8192:
            return None
        offsets, vertices, gradients, diagonal, _target = packed
        if type(vertices) is not np.ndarray or len(vertices) > 131072:
            return None
        component_offsets = _sweep_component_offsets(packed, group, velocity, minv, lam)
        if component_offsets is None:
            return None
        if (
            group.start < 0
            or group.stop > len(diagonal)
            or offsets[0] != 0
            or offsets[-1] != len(vertices)
            or np.any(np.diff(offsets) < 1)
            or np.any(np.diff(offsets) > 64)
        ):
            return None
        rows = []
        for k in group:
            sl = slice(offsets[k], offsets[k + 1])
            vs, ga = vertices[sl], gradients[sl]
            indices = vs + component_offsets
            rows.append((vs, ga, indices, ga.T, minv[indices]))
        return partial(_sweep, packed, group, minv=minv, _rows=tuple(rows))
    except (MemoryError, ValueError, TypeError, IndexError, OverflowError):
        return None


def python_kernels() -> "RegnControlKernels":
    from imppy.regncontrol.cell_impulse import cell_jacobians_reference
    from imppy.regncontrol.distortion_control import (
        dc_impulse_rows_reference,
        evaluate_corner_force_reference,
        update_dc_fields_reference,
    )
    from imppy.regncontrol.pgs import impulse_pair_sweep, impulse_patch_sweep
    from imppy.regncontrol.stability import (
        element_nodal_stiffness,
        nodal_gradient_bound,
        transformed_gradient_bound,
    )

    return RegnControlKernels(
        "python",
        "",
        1,
        dc_impulse_rows_reference,
        _sweep,
        _check,
        _preflight,
        _corner_candidates,
        evaluate_corner_force_reference,
        update_dc_fields_reference,
        element_nodal_stiffness,
        _velocity_kick,
        nodal_gradient_bound,
        cell_jacobians_reference,
        impulse_pair_sweep,
        impulse_patch_sweep,
        transformed_gradient_bound=transformed_gradient_bound,
        prepare_impulse_pairs=partial(
            _prepare_python_pairs, (_sweep, _check, impulse_pair_sweep, impulse_patch_sweep)
        ),
        prepare_impulse_sweep=partial(
            _prepare_python_sweep, (_sweep, _check, impulse_pair_sweep, impulse_patch_sweep)
        ),
    )


def _check_companion_artifacts(extension: ModuleType, stamp: str) -> None:
    """Validate the two source-bound executables at kernel selection."""
    import json
    import os

    if not _CPP_COMPANIONS:
        if getattr(extension, "coarse_worker_supported", None) is not False:
            raise RuntimeError(
                "The native bundle must declare its unavailable isolated coarse worker"
            )
        return
    module_path = extension.__file__
    if module_path is None:
        raise RuntimeError("RegnControl extension has no binary path")
    binary = Path(module_path).resolve()
    directory = binary.parent
    try:
        record = json.loads((directory / "build_manifest.json").read_text())
        if (
            record["source_sha256"] != stamp
            or record["domain"] != "regncontrol"
            or record["binary"] != binary.name
            or hashlib.sha256(binary.read_bytes()).hexdigest() != record["binary_sha256"]
        ):
            raise ValueError("stale build manifest or extension artifact")
        expected = {item["binary"]: item for item in record["companions"]}
        if set(expected) != set(_CPP_COMPANIONS):
            raise ValueError("incomplete companion manifest")
        for name in _CPP_COMPANIONS:
            path = directory / name
            if path.is_symlink() or not path.is_file() or not os.access(path, os.X_OK):
                raise ValueError("missing/non-executable companion " + name)
            entry = expected[name]
            if (
                entry["source_sha256"] != stamp
                or hashlib.sha256(path.read_bytes()).hexdigest() != entry["binary_sha256"]
            ):
                raise ValueError("stale companion " + name)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise RuntimeError("Stale regncontrol companion: rebuild with make native") from error


def cpp_kernels(threads: int = 1, persistent_coarse_worker: bool = False) -> "RegnControlKernels":
    if persistent_coarse_worker and not _CPP_COMPANIONS:
        raise ValueError(
            "The persistent coarse worker requires Linux; disable coarse_persistent_worker"
        )
    from imppy.cpp._native_layout import verify_native_bundle

    verify_native_bundle(_CPP_MODULE, cpp_source_sha256())
    try:
        ext = importlib.import_module(_CPP_MODULE)
    except ImportError as exc:
        raise RuntimeError("RegnControl C++ extension missing: run make native") from exc
    stamp = cpp_source_sha256()
    if getattr(ext, "SOURCE_SHA256", "") != stamp:
        raise RuntimeError("Stale regncontrol C++ extension: rebuild with make native")
    _check_companion_artifacts(ext, stamp)
    _screen_self_test(ext)
    ops = _native_impulse(ext)
    ext.set_threads(int(threads))
    from imppy.fem.fields import as_array
    from imppy.regncontrol.distortion_control import (
        dc_impulse_rows_compiled,
        evaluate_corner_force_compiled,
        update_dc_fields_compiled,
    )

    def bind_rows(**caches: "Unpack[_ScanCaches]") -> "_RowBuilder":
        def build_rows(
            vel_arr: npt.NDArray[np.float64], dt_step: float, **kwargs: Any
        ) -> "tuple[PackedImpulseRows, _I64, bool]":
            return dc_impulse_rows_compiled(
                vel_arr,
                dt_step,
                point_rows=ext.impulse_rows,
                corner_candidates=ext.corner_candidates,
                **caches,
                **kwargs,
            )

        return build_rows

    def fixed_start_rebuild() -> "_RowBuilder":
        # Each corrective scan owns its fixed-start cache.
        return bind_rows(_fixed_start=[])

    def screened_reuse() -> "tuple[_RowBuilder, _RowBuilder]":
        # Only the two scans of one impulse share screened SVD factors.
        screened: list[Any] = []
        return bind_rows(_screened=screened), bind_rows(_fixed_start=[], _screened=screened)

    rows = bind_rows()
    vars(rows).update(
        _fixed_start_rebuild=(rows, fixed_start_rebuild),
        _screened_reuse=(rows, screened_reuse),
    )

    def sweep(
        packed: "_Packed",
        group: npt.ArrayLike,
        velocity: npt.NDArray[np.float64],
        minv: npt.NDArray[np.float64],
        lam: npt.NDArray[np.float64],
        relaxation: float = 1.0,
    ) -> None:
        ops.impulse_sweep(
            *packed, np.asarray(group, dtype=np.int64), velocity, minv, lam, relaxation
        )

    def check(
        packed: "_Packed",
        velocity: npt.NDArray[np.float64],
        lam: npt.NDArray[np.float64],
        atol_lam: npt.ArrayLike,
        atol_phi: npt.ArrayLike,
        rtol: float,
    ) -> tuple[bool, float, float, float]:
        return ops.impulse_check(
            *packed, velocity, lam, np.asarray(atol_lam), np.asarray(atol_phi), rtol
        )

    def preflight(
        packed: "_Packed",
        velocity: npt.NDArray[np.float64],
        dt: float,
        stretch_atol: float,
        fe_factor: float,
        eps: float,
    ) -> tuple[bool, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        return ops.impulse_preflight(*packed, velocity, dt, stretch_atol, fe_factor, eps)

    def pair_sweep(
        packed: "_Packed",
        group: npt.ArrayLike,
        owners: npt.NDArray[np.int64],
        base_count: int,
        velocity: npt.NDArray[np.float64],
        minv: npt.NDArray[np.float64],
        lam: npt.NDArray[np.float64],
    ) -> int:
        return ops.impulse_pair_sweep(
            *packed, np.asarray(group, dtype=np.int64), owners, base_count, velocity, minv, lam
        )

    def patch_sweep(
        packed: "_Packed",
        velocity: npt.NDArray[np.float64],
        minv: npt.NDArray[np.float64],
        lam: npt.NDArray[np.float64],
    ) -> int:
        return ops.impulse_patch_sweep(*packed, velocity, minv, lam)

    def prepare(
        packed: "_Packed",
        minv: npt.NDArray[np.float64],
        owners: npt.NDArray[np.int64],
        base_count: int,
        groups: "ColourGroups | list[npt.NDArray[np.int64]] | list[range]",
        al: npt.NDArray[np.float64],
        ap: npt.NDArray[np.float64],
        rtol: float,
    ) -> "PreparedImpulse":
        return ops.PreparedImpulse(
            *packed,
            minv,
            owners,
            base_count,
            [np.asarray(g, dtype=np.int64) for g in groups],
            al,
            ap,
            rtol,
        )

    vars(prepare)["_disjoint_colour"] = (prepare, ops.PreparedImpulse)

    def corner_force_eval(dt_step_loc: float, **kwargs: Any) -> None:
        evaluate_corner_force_compiled(dt_step_loc, evaluate=ext.corner_force_pairs, **kwargs)

    def barrier_fields(**kwargs: Any) -> None:
        update_dc_fields_compiled(evaluate=ext.barrier_fields, **kwargs)

    def element_stiffness(
        S: npt.NDArray[np.float64],
        U: npt.NDArray[np.float64],
        Vt: npt.NDArray[np.float64],
        *,
        cfg: "Config",
        gp: "GpLayout",
        dcv: "Geometry",
        hist: "GpState",
        mgp_diag: npt.NDArray[np.float64],
        gp_J_all: list[npt.NDArray[np.float64]],
        n_verts: int,
        weights: npt.NDArray[np.float64] | None,
        thermal_bulk: npt.NDArray[np.float64] | None = None,
    ) -> npt.NDArray[np.float64]:
        if cfg.thermal.dilatation and thermal_bulk is None:
            raise ValueError("Level 2 requires an accepted adiabatic bulk tangent")
        if thermal_bulk is not None and not cfg.thermal.dilatation:
            raise ValueError("adiabatic bulk override requires thermal.dilatation")
        mask = np.ones(gp.n_gp) if not cfg.scenario.rigid_bullet else (gp.mat_idx == 0)
        activity = np.ones(gp.n_gp) if weights is None else weights
        return ops.element_stiffness(
            S,
            U,
            Vt,
            dcv.gradN,
            dcv.elverts,
            dcv.gp2el,
            gp.kappa,
            gp.mu,
            gp_J_all[0],
            as_array(hist.seq.vec),
            as_array(hist.p.vec),
            mgp_diag,
            mask,
            activity,
            n_verts,
            cfg.model.constitutive_model == "hyper",
            cfg.limits.j_comp_min,
            thermal_bulk,
        )

    # Independent screening/kicks can use threads. PGS remains sequential
    # within each colour: the MPI runtime publishes shared velocities.
    return RegnControlKernels(
        "cpp",
        stamp,
        int(threads),
        rows,
        sweep,
        check,
        preflight,
        ext.corner_candidates,
        corner_force_eval,
        barrier_fields,
        element_stiffness,
        ext.velocity_kick,
        ext.nodal_gradient_bound,
        ext.cell_jacobians,
        pair_sweep,
        patch_sweep,
        prepare,
        lambda matrix, grad, vertices, ge, coeff, nv: ext.nodal_gradient_bound(
            grad, vertices, ge, coeff, nv, matrix
        ),
        geometric_points=ext.geometric_points,
        mass_scaled_maxima=ext.mass_scaled_maxima,
        coarse_projection=(
            CoarseProjectionService(
                ext.coarse_projection,
                ext.coarse_projection_with_dual,
                ext.coarse_projection_batch,
                workspace_bytes=allocation_workspace_bytes(),
                persistent=bool(persistent_coarse_worker),
            )
            if _CPP_COMPANIONS
            else None
        ),
        coarse_labels=ext.coarse_labels,
        coarse_csr_fill=ext.coarse_csr_fill,
        exact_cell_positive=ext.exact_cell_positive,
        exact_negative_hex_point=ext.exact_negative_hex_point,
        hourglass_viscous_force=ext.hourglass_viscous_force,
        hourglass_viscous_rows=ext.hourglass_viscous_rows,
        transformed_gradient_bound_pair=lambda matrix, grad, vertices, ge, first, second, nv: (
            ext.nodal_gradient_bound_pair(grad, vertices, ge, first, second, nv, matrix)
        ),
    )


def select_regncontrol_kernels(
    cfg: "Config", *, comm: "Intracomm | None" = None
) -> "RegnControlKernels":
    """Select locally, or agree startup on an explicit communicator."""
    from imppy.mpi.distributed import select_rank_local_kernels

    return select_rank_local_kernels(
        cfg,
        lambda: (
            cpp_kernels(
                cfg.output.threads,
                bool(getattr(cfg.distortion, "dc_coarse_persistent_worker", False)),
            )
            if cfg.kernels.use_cpp
            else python_kernels()
        ),
        "regncontrol",
        comm=comm,
    )
