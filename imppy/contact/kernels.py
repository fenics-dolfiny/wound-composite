"""Contact numerics implementation: Python or C++ (execution.use_cpp).

ContactKernels groups the callables used by the closest-point family -- the
exact per-face evaluator, the batched quad kernel, the convexity and
lower-bound certificates, complete geometry stencils, batched
normal/friction response, ordered force assembly and the complete local
history transaction -- and the supporting local numerical services. The
implementations retain the declared callable contracts; arithmetic order
and impact result bits are not numerical acceptance requirements. Source
stamps detect stale builds; load checks and differential witnesses test the
local arithmetic separately. None alone certifies whole-run parity or
physical prediction. Run-level evidence belongs to the verification
captures.

When execution.use_cpp is enabled, the run requires a native extension
built from the current sources. A missing or stale extension prevents
startup.

The statistics dict _CP_STATS of imppy/contact/geometry.py stays the single
authority in both modes: the C++ returns each call's increments and the
binding merges them, so passive-search and rollback snapshots read the same
keys either way. These counters alone are not terminal run evidence.
"""

from __future__ import annotations

import hashlib
import importlib
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from imppy.contact import geometry as _cg
from imppy.contact import law as _law
from imppy.contact import reverse as _rev
from imppy.contact import search as _cs
from imppy.contact import state as _cst
from imppy.contact import work as _cl
from imppy.contact.spatial import AABBIndex, owner_groups, pack_candidate_reply, remap_candidates
from imppy.fem import validity as _gv

if TYPE_CHECKING:
    from mpi4py.MPI import Intracomm

    from imppy.config import Config
    from imppy.contact.features import FeatureGeometry
    from imppy.contact.surface import ShareTable

    class NativeNodalScale:
        """Opaque snapshot of the native volume data for one layer."""

    class NativeFaceShares:
        """Opaque native copy of an immutable face table."""

    _F64 = npt.NDArray[np.float64]
    _I64 = npt.NDArray[np.int64]
    _Mask = npt.NDArray[np.bool_]
    _Stats = dict[str, float]
    _Param = tuple[float, float]
    _FaceResult = tuple[_F64, _F64, _F64 | None, float, float, float, tuple[float, ...] | None]
    _OrderedFace = tuple[list[int | np.int64], *_FaceResult]
    _BatchResult = tuple[_F64, _F64, _F64, _F64, _F64, _Mask, _F64, _Mask]
    _Validity = tuple[_I64, _F64]
    _Certificate = tuple[_I64, _F64, _F64, _F64]
    _QuadResult = tuple[float, float, _F64, _F64, bool, str]
    _Hessian = tuple[float, _F64, float]

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.dirname(_PACKAGE_DIR)
_CPP_DIR = os.path.join(_PACKAGE_DIR, "cpp")
# The files the extension's stamp covers, hashed in this order: the C++
# sources, configured build definitions and Python numerical owners -- an
# edit on either side of the boundary invalidates the build until it is
# rebuilt. The native installer checks source identity and runtime
# arithmetic on admission.

# Runtime calibration checks represented-input equations and error bounds.
_CPP_SOURCES = (
    os.path.join(_SRC_DIR, "cpp/_native_layout.py"),
    os.path.join(_CPP_DIR, "array_bindings.h"),
    os.path.join(_SRC_DIR, "cpp/native_output.cmake"),
    os.path.join(_CPP_DIR, "__init__.py"),
    os.path.join(_SRC_DIR, "cpp", "numerics_cpp", "mpi_check.hpp"),
    os.path.join(_SRC_DIR, "cpp/_exact_binary64.py"),
    os.path.join(_SRC_DIR, "cpp", "numerics_cpp", "exact_binary64.hpp"),
    os.path.join(_SRC_DIR, "cpp", "numerics_cpp", "pyfloat.hpp"),
    os.path.join(_SRC_DIR, "cpp", "numerics_cpp", "array_math.hpp"),
    os.path.join(_CPP_DIR, "kernels.hpp"),
    os.path.join(_CPP_DIR, "validity.hpp"),
    os.path.join(_CPP_DIR, "pairs.hpp"),
    os.path.join(_CPP_DIR, "geometry_fd.hpp"),
    os.path.join(_CPP_DIR, "features.hpp"),
    os.path.join(_PACKAGE_DIR, "features.py"),
    os.path.join(_CPP_DIR, "law.hpp"),
    os.path.join(_SRC_DIR, "contact/law.py"),
    os.path.join(_CPP_DIR, "tangent.hpp"),
    os.path.join(_PACKAGE_DIR, "tangent.py"),
    os.path.join(_CPP_DIR, "state.hpp"),
    os.path.join(_CPP_DIR, "local_bindings.cpp"),
    os.path.join(_CPP_DIR, "execution.hpp"),
    os.path.join(_SRC_DIR, "contact/nts.py"),
    os.path.join(_SRC_DIR, "contact/operator.py"),
    os.path.join(_PACKAGE_DIR, "selection.py"),
    os.path.join(_PACKAGE_DIR, "record.py"),
    os.path.join(_CPP_DIR, "selection.hpp"),
    os.path.join(_CPP_DIR, "selection_bindings.cpp"),
    os.path.join(_CPP_DIR, "selection_bindings.h"),
    os.path.join(_CPP_DIR, "operator.hpp"),
    os.path.join(_CPP_DIR, "preparation.hpp"),
    os.path.join(_CPP_DIR, "ordering.hpp"),
    os.path.join(_CPP_DIR, "ordering_bindings.cpp"),
    os.path.join(_CPP_DIR, "reverse.hpp"),
    os.path.join(_CPP_DIR, "reverse_index.hpp"),
    os.path.join(_CPP_DIR, "reverse_protocol.hpp"),
    os.path.join(_CPP_DIR, "lifecycle.hpp"),
    os.path.join(_CPP_DIR, "lifecycle_protocol.hpp"),
    os.path.join(_CPP_DIR, "lifecycle_bindings.cpp"),
    os.path.join(_SRC_DIR, "contact/distributed/migration.py"),
    os.path.join(_SRC_DIR, "contact/distributed/entries.py"),
    os.path.join(_SRC_DIR, "contact/distributed/volume.py"),
    os.path.join(_CPP_DIR, "protocol.hpp"),
    os.path.join(_CPP_DIR, "protocol_bindings.h"),
    os.path.join(_CPP_DIR, "core_lending.hpp"),  # lend-only core lending of the owner reply
    os.path.join(_CPP_DIR, "protocol_bindings.cpp"),
    os.path.join(_CPP_DIR, "search_protocol.hpp"),
    os.path.join(_CPP_DIR, "search_bindings.cpp"),
    os.path.join(_CPP_DIR, "face_bindings.h"),
    os.path.join(_CPP_DIR, "distributed.hpp"),
    os.path.join(_CPP_DIR, "distributed_bindings.cpp"),
    os.path.join(_CPP_DIR, "distributed_volume.hpp"),
    os.path.join(_CPP_DIR, "distributed_volume_bindings.h"),
    os.path.join(_CPP_DIR, "nodal_domain.hpp"),
    os.path.join(_PACKAGE_DIR, "patch_distance.py"),
    os.path.join(_CPP_DIR, "distributed_accounting.hpp"),
    os.path.join(_CPP_DIR, "history_bindings.h"),
    os.path.join(_CPP_DIR, "search.hpp"),
    os.path.join(_SRC_DIR, "contact/reverse.py"),
    os.path.join(_CPP_DIR, "bindings.cpp"),
    os.path.join(_CPP_DIR, "CMakeLists.txt"),
    os.path.join(_CPP_DIR, "spatial.hpp"),
    os.path.join(_SRC_DIR, "contact/spatial.py"),
    os.path.join(_SRC_DIR, "contact/geometry.py"),
    os.path.join(_SRC_DIR, "contact/search.py"),
    os.path.join(_SRC_DIR, "fem/validity.py"),
    os.path.join(_SRC_DIR, "fem/_exact_cell.py"),
    os.path.join(_SRC_DIR, "contact/state.py"),
    os.path.join(_SRC_DIR, "contact/work.py"),
    os.path.join(_PACKAGE_DIR, "endpoint_work.py"),
    os.path.join(_CPP_DIR, "work.hpp"),
    os.path.join(_CPP_DIR, "force_work.hpp"),
    os.path.join(_PACKAGE_DIR, "accounting_guards.py"),
    # the body-membership admission: the Python reference and its native
    # mirror
    os.path.join(_PACKAGE_DIR, "membership.py"),
    os.path.join(_CPP_DIR, "membership.hpp"),
    # Tributary areas, compact topology and the complete native
    # engine/lifecycle also have maintained Python references.
    os.path.join(_PACKAGE_DIR, "kernels.py"),
    os.path.join(_PACKAGE_DIR, "surface.py"),
    os.path.join(_PACKAGE_DIR, "setup.py"),
    *(
        os.path.join(_PACKAGE_DIR, "distributed", name + ".py")
        for name in ("solver", "surface", "features", "transport", "balance", "native")
    ),
)
_CPP_MODULE = "imppy.contact.cpp._contact_cpp"


@dataclass(frozen=True, slots=True)
class ContactKernels:
    """Built-once contact services for a run.

    Arithmetic members are rank-local. The distributed_contact member is
    the collective native MPI controller, with its own communicator
    contract.
    """

    name: str  # 'python' | 'cpp'
    source_sha256: str  # the C++ sources the extension was built from ('' for python)
    threads: int  # OpenMP threads over the lanes of the batched C++ entries (1 for python)
    # --- what imppy/contact/nts.py calls ---------------------------------
    face_closest_eval: Callable  # face_closest_eval
    geometry_fd_rows: Callable  # complete fixed-face derivative stencil
    contact_law_batch: Callable  # normal/damping + transported stick-slip response
    scatter_pair_forces: Callable  # ordered owner-local force/history assembly
    centroid_candidates: Callable  # canonical reverse top-k, bounded native heap
    face_group_geometry: Callable  # triangle/quad centroids, raw normals and edge bounds
    forward_owner_geometry: Callable  # fused owner gathers, geometry and validity masks
    forward_owner_precompute: (
        Callable[
            ...,
            tuple[
                tuple[
                    npt.NDArray[np.float64],
                    npt.NDArray[np.float64],
                    npt.NDArray[np.float64],
                    npt.NDArray[np.bool_],
                    int,
                    int,
                    dict[str, int],
                ],
                npt.NDArray[np.bool_],
                dict[str, float | list[tuple[int, int, float, float]]],
            ],
        ]
        | None
    )  # required with contact_step; None in the Python reference
    owner_groups: Callable  # first-encounter cell groups for validity preparation
    screen_forward_candidates: Callable  # full/compact CSR tangential screening
    reverse_quad_eval: Callable  # indexed quad gather + existing closest-point solver
    exact_reverse_quads: Callable  # independent exact owner reroutes, scalar lane order
    select_hybrid_batched: (
        Callable  # the hybrid selector of every searched node in one call; the python lane is
    )
    # imppy.contact.search.select_hybrid_batched_reference over the
    # reference helper, the C++ its mirror
    quad_closest_eval: Callable  # fast_quad_closest_eval (batched)
    convex_on_patches: Callable  # cp_convex_on_patches (batched)
    patch_lower_bound: Callable  # cp_patch_lower_bound (batched)
    # --- the per-step validity certificates (imppy/fem/validity.py) -----
    hex_validity: Callable  # hex_validity(X, ref, max_depth=3) -> (verdict, min_corner)
    wedge_validity: Callable  # wedge_validity(X, ref, max_depth=3) -> (verdict, min_endpoint)
    tet_validity: Callable  # tet_validity(X, ref) -> (verdict, d)
    hex_certificate: (
        Callable  # hex_certificate(X, ref, max_depth=3) -> (verdict, min_corner, tau, bmin)
    )
    wedge_certificate: (
        Callable  # wedge_certificate(X, ref, max_depth=3) -> (verdict, min_endpoint, tau, bmin)
    )
    tet_certificate: (
        Callable  # tet_certificate(X, ref) -> (verdict, d, tau, d): tau the rounding reserve
    )
    cell_validity: Callable  # whole-cell pointwise-reference polynomial margin
    cell_witness: Callable  # same verdict and verified subcell reference location
    cell_validity_carried: Callable | None  # optional coordinate-only HEX positive proof reuse
    quad_face_validity: Callable  # quad_face_validity(P, degeneracy_eps) -> verdict
    triangle_face_validity: (
        Callable  # triangle_face_validity(P, degeneracy_eps) -> verdict (the triangles' floor)
    )
    # --- the per-pair helpers of the scalar physics loop -----------------
    slip_transport: Callable  # slip_transport(s_prev, n_prev, n_cur)
    pair_material_point: Callable  # pair_material_point(weights, verts, cur_coords)
    cell_layers: (
        Callable  # cell_layers(face_pts, cell_pts) -> (E, V / A): a face's owner-cell layers
    )
    candidate_geometry: (
        Callable  # candidate_geometry(weights, verts, normal, cur_coords, extra_finite=())
    )
    polygon_normal_newell: Callable  # polygon_normal_newell(pts)
    pair_force_map: Callable  # pair_force_map(slave, verts, weights, force_slave)
    nodal_work: Callable  # nodal_work(force_map, du_nodes)
    cross3: Callable  # np.cross on two 3-vectors (elementwise: address-free)
    norm3: Callable  # np.linalg.norm of one 3-vector's VALUES (see _norm3_of_values)
    # --- the solvers underneath, for the witnesses ------------
    quad_closest_robust: Callable  # quad_closest_robust
    certify_global: Callable  # _cp_certify_global: the witness's global certificate
    # (imppy.tools.contact_surface_witness); the C++ one has no BLAS
    # reduction
    bilinear_quad_eval_3d: Callable  # bilinear_quad_eval_3d
    convex_exterior_repair: Callable  # cp_convex_exterior_repair
    convex_on_patch: Callable  # cp_convex_on_patch
    edge_param: Callable  # cp_edge_param
    free_hessian_min: Callable  # cp_free_hessian_min
    projected_kkt: Callable  # cp_projected_kkt
    surface_point: Callable  # cp_surface_point
    aabb_index: Callable  # rank-local conservative spatial index
    pack_candidate_reply: Callable  # outgoing candidate IDs + required history support
    remap_candidates: Callable  # received CSR IDs -> canonical compact face indices
    contact_step: Callable | None = (
        None  # complete local transaction; None selects the Python reference
    )
    nodal_volume_scale: Callable[[dict[str, object]], NativeNodalScale] | None = (
        None  # validated immutable volume scale, cached per layer generation
    )
    face_shares: Callable[[ShareTable], NativeFaceShares] | None = None
    forward_topology: Callable | None = None  # private immutable numbering-scoped snapshots
    forward_selection: Callable | None = None  # native tracked/fallback lanes and packed winners
    distributed_contact: Callable | None = (
        None  # persistent native MPI controller, constructed once
    )
    contact_lifecycle: Callable | None = None  # native closure/remap at a topology input boundary
    feature_topology: Callable[..., FeatureGeometry] | None = (
        None  # complete physical-boundary incidence; Python reference when None
    )

    def __post_init__(self) -> None:
        if self.contact_step is not None:
            self.require_native()

    def require_native(self) -> None:
        """Require the native preparation and selection services."""
        if (
            self.contact_step is None
            or self.forward_owner_precompute is None
            or self.forward_selection is None
        ):
            raise ValueError(
                "native contact requires complete preparation, selection and transaction services"
            )


def cpp_source_sha256() -> str:
    """Return the extension's stamp: sha256 of _CPP_SOURCES in order."""
    h = hashlib.sha256()
    for path in _CPP_SOURCES:
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def _bits(x: object) -> bytes:
    return np.asarray(x, dtype=float).view(np.uint64).tobytes()


def check_transcribed_constants(ext: ModuleType) -> list[Any]:
    """Check transcribed constants against the Python values, bit for bit.

    Returns the list of disagreements (empty = fine).
    """
    pairs = (
        ("CP_FP_ALLOWANCE", _cg._CP_FP_ALLOWANCE),
        ("CP_CERT_RTOL", _cg._CP_CERT_RTOL),
        ("CP_CERT_FLOOR_REL", _cg._CP_CERT_FLOOR_REL),
        ("CP_CERT_MAX_BOXES", _cg._CP_CERT_MAX_BOXES),
        ("GN_MAX_IT_EXT", _cs._GN_MAX_IT_EXT),
        ("EPS_J", _gv.EPS_J),
        ("CP_BERN_T", _cg._CP_BERN_T),
        ("CP_CORNER_PARAM", _cg._CP_CORNER_PARAM),
        ("PARTITION_TOL", _cst._PARTITION_TOL),
        ("GN_SINGULAR_REL", _cg._GN_SINGULAR_REL),
        ("GUARD_EPS", _cg._GUARD_EPS),
    )
    bad = []
    for name, want in pairs:
        have = getattr(ext, name, None)
        if have is None or _bits(have) != _bits(want):
            bad.append(f"{name}: extension {have!r}, python {want!r}")
    return bad


def _polynomial_roundoff_ok(
    value: float, terms: Sequence[tuple[float, ...]], operations: int
) -> bool:
    """Independent represented-input calibration, scaled by conditioning.

    gamma_n bounds ordinary product/reduction rounding; an n-min-subnormal
    allowance covers gradual underflow. This validates the sampled
    primitive, not a geometric certificate: production interval/exact
    predicates remain responsible for conservative decisions. No BLAS
    association is prescribed.
    """
    import math
    from fractions import Fraction

    from imppy.cpp._exact_binary64 import binary64

    if not math.isfinite(float(value)):
        return False
    exact = Fraction(0)
    magnitude = Fraction(0)
    for factors in terms:
        product = Fraction(1)
        for factor in factors:
            if not math.isfinite(float(factor)):
                return False
            product *= binary64(factor)
        exact += product
        magnitude += abs(product)
    unit = Fraction(1, 2**53)
    gamma = operations * unit / (1 - operations * unit)
    allowance = gamma * magnitude + Fraction(operations, 2**1074)
    return abs(binary64(value) - exact) <= allowance


def arithmetic_self_test(ext: ModuleType) -> list[Any]:
    """Qualify runtime arithmetic before a closest-point evaluation.

    Basic dot/determinant/matmul and weighted-point results have
    independent represented-input forward-error checks. Their association
    and numerical-zero signs need not match another BLAS. Powers, lengths
    and all sampled contraction families use their equations and
    product-scale rounding bounds. Geometry certification still uses the
    production interval/exact predicates, never these sample bounds.
    """
    import math
    from fractions import Fraction as Q

    rng = np.random.default_rng(20260905)
    bad = []
    n_dot = 0
    for _ in range(96):
        a = rng.standard_normal(3) * 10.0 ** rng.integers(-5, 5)
        b = rng.standard_normal(3) * 10.0 ** rng.integers(-5, 5)
        terms: list[tuple[float, ...]] = list(zip(a, b))
        if not (
            _polynomial_roundoff_ok(ext.dot3_fresh(a, b), terms, 8)
            and _polynomial_roundoff_ok(np.dot(a, b), terms, 8)
        ):
            n_dot += 1
        buf = np.zeros(16)
        start = ((-buf.ctypes.data) % 64 + 8) // 8
        v8 = buf[start : start + 3]
        v8[:] = b
        if not (
            _polynomial_roundoff_ok(ext.dot3_off8(a, v8), terms, 8)
            and _polynomial_roundoff_ok(np.dot(a, v8), terms, 8)
        ):
            n_dot += 1
    if n_dot:
        bad.append(
            "3-vector dot violates its represented-input product/reduction error bound ("
            f"{int(n_dot)} of 192)"
        )
    z = np.array([-0.0, -0.0, -0.0])
    if float(z.sum()) != 0.0 or float(np.dot(z, np.ones(3))) != 0.0:
        bad.append("zero reductions changed their numerical value")
    # Equal zero bounds represent the same real number. These sites feed
    # weights, lengths and coefficient comparisons, never a reciprocal
    # whose infinity sign carries meaning. fold_param consumes sign only at
    # |v|>=1; the remaining copysign sites use signed geometric gaps, not
    # bound ties.
    if any(
        float(value) != 0.0
        for value in (
            np.maximum(-0.0, 0.0),
            np.maximum(0.0, -0.0),
            np.minimum(-0.0, 0.0),
            np.clip(-0.0, 0.0, 1.0),
            np.min(np.array([0.0, -0.0])),
        )
    ):
        bad.append("zero-bound selectors changed their numerical value")
    n_pow = n_hyp = 0
    for _ in range(400):
        x = float(rng.standard_normal() * 10.0 ** rng.integers(-12, 4))
        if not (
            _polynomial_roundoff_ok(ext.py_sq(x), [(x, x)], 2)
            and _polynomial_roundoff_ok(x**2, [(x, x)], 2)
        ):
            n_pow += 1
        y = float(rng.standard_normal() * 10.0 ** rng.integers(-12, 4))
        # Check the norm equation in exact rational arithmetic. Squaring
        # the returned float here is exact, so no rounded reference
        # sqrt/hypot or libm algorithm is an oracle. gamma_8 covers a
        # scaled correctly rounded norm's squared residual on these finite
        # bounded inputs.
        square = Q(x) ** 2 + Q(y) ** 2
        eps = Q(1, 2**53)
        gamma = 8 * eps / (1 - 8 * eps)

        def norm_ok(value: float) -> bool:
            value = float(value)
            return (
                math.isfinite(value)
                and value >= 0.0
                and abs(Q(value) ** 2 - square) <= gamma * square + Q(8, 2**1074)
            )

        if not (norm_ok(ext.py_hypot(x, y)) and norm_ok(math.hypot(x, y))):
            n_hyp += 1
    if n_pow:
        bad.append(f"square violates its represented-input rounding bound ({int(n_pow)} of 400)")
    if n_hyp:
        bad.append(
            f"hypot violates its independent squared-norm residual bound ({int(n_hyp)} of 400)"
        )
    n_det = 0
    for _ in range(128):
        A = (np.eye(3) + 0.5 * rng.standard_normal((3, 3))) * 10.0 ** rng.integers(-5, 1)
        terms = [
            (A[0, 0], A[1, 1], A[2, 2]),
            (-A[0, 0], A[1, 2], A[2, 1]),
            (-A[0, 1], A[1, 0], A[2, 2]),
            (A[0, 1], A[1, 2], A[2, 0]),
            (A[0, 2], A[1, 0], A[2, 1]),
            (-A[0, 2], A[1, 1], A[2, 0]),
        ]
        # Three-by-three partial pivoting has growth at most four. The
        # calibration allowance additionally covers its bounded-range
        # logarithm/exponential reconstruction; cancellation scales with
        # the six-product permanent, never with the possibly tiny
        # determinant.
        if not (
            _polynomial_roundoff_ok(ext.det3(A), terms, 128)
            and _polynomial_roundoff_ok(np.linalg.det(A), terms, 128)
        ):
            n_det += 1
    if n_det:
        bad.append(
            "3x3 determinant violates its conditioning-scaled calibration bound ("
            f"{int(n_det)} of 128)"
        )
    N = rng.standard_normal((5, 4))
    P = rng.standard_normal((4, 3)) * 1e-3
    ref = N @ P
    ok = True
    for i in range(5):
        for d in range(3):
            terms = [(N[i, k], P[k, d]) for k in range(4)]
            scalar = (((0.0 + N[i, 0] * P[0, d]) + N[i, 1] * P[1, d]) + N[i, 2] * P[2, d]) + N[
                i, 3
            ] * P[3, d]
            ok &= _polynomial_roundoff_ok(ref[i, d], terms, 8) and _polynomial_roundoff_ok(
                scalar, terms, 8
            )
    if not ok:
        bad.append("matmul (n,4)@(4,3) violates its product/reduction error bound")
    Nn = rng.standard_normal((5, 4, 3))
    nm = rng.standard_normal((5, 3))
    ref = np.einsum("ncd,nd->nc", Nn, nm)
    ok = True
    for i in range(5):
        for c in range(4):
            ok &= _polynomial_roundoff_ok(ref[i, c], [(Nn[i, c, d], nm[i, d]) for d in range(3)], 6)
    if not ok:
        bad.append("einsum 'ncd,nd->nc' violates its product/reduction error bound")

    # the facts the first version of this test left out: the sequential
    # einsums of the lanes and the certificates, the three-operand
    # Bernstein einsum, numpy's pairwise sum, the tie rule of a reduction,
    # the gemv row order, the stacked matmul, the material point.
    def seq_from0(terms: list[float]) -> float:
        acc = 0.0
        for t in terms:
            acc = acc + t
        return acc

    Nl = rng.standard_normal((6, 4))
    Ql = rng.standard_normal((6, 4, 3)) * 1e-3
    ref = np.einsum("pk,pkd->pd", Nl, Ql)
    if not all(
        _polynomial_roundoff_ok(ref[p_, d], [(Nl[p_, k], Ql[p_, k, d]) for k in range(4)], 8)
        for p_ in range(6)
        for d in range(3)
    ):
        bad.append("einsum 'pk,pkd->pd' violates its product/reduction error bound")
    Nb = rng.standard_normal((7, 4))
    ref = np.einsum("bk,nkd->nbd", Nb, Ql)
    if not all(
        _polynomial_roundoff_ok(ref[n_, b, d], [(Nb[b, k], Ql[n_, k, d]) for k in range(4)], 8)
        for n_ in range(6)
        for b in range(7)
        for d in range(3)
    ):
        bad.append("einsum 'bk,nkd->nbd' violates its product/reduction error bound")
    for na in (6, 8):
        g = rng.standard_normal((na, 3))
        Xe = rng.standard_normal((3, na, 3)) * 1e-3
        ref = np.einsum("ak,nad->nkd", g, Xe)
        if not all(
            _polynomial_roundoff_ok(
                ref[n_, k, d], [(g[a, k], Xe[n_, a, d]) for a in range(na)], 2 * na
            )
            for n_ in range(3)
            for k in range(3)
            for d in range(3)
        ):
            bad.append(
                f"einsum 'ak,nad->nkd' (a={int(na)}) violates its product/reduction error bound"
            )
    G27 = rng.standard_normal((27, 8, 3))
    X8 = rng.standard_normal((2, 8, 3)) * 1e-3
    ref = np.einsum("pak,nad->npkd", G27, X8)
    if not all(
        _polynomial_roundoff_ok(
            ref[n_, p_, k, d], [(G27[p_, a, k], X8[n_, a, d]) for a in range(8)], 16
        )
        for n_ in range(2)
        for p_ in range(27)
        for k in range(3)
        for d in range(3)
    ):
        bad.append("einsum 'pak,nad->npkd' violates its product/reduction error bound")
    T = _cg._CP_BERN_T
    c3 = rng.standard_normal((3, 3, 3)) * 10.0 ** rng.integers(-6, 2, size=(3, 1, 1))
    ref = np.einsum("ia,nab,jb->nij", T, c3, T)
    ok = True
    for n_ in range(3):
        for i in range(3):
            for j in range(3):
                ok &= _polynomial_roundoff_ok(
                    ref[n_, i, j],
                    [(T[i, a], c3[n_, a, b], T[j, b]) for a in range(3) for b in range(3)],
                    32,
                )
    if not ok:
        bad.append("einsum 'ia,nab,jb->nij' violates its product/reduction error bound")
    c9 = np.abs(rng.standard_normal((4, 3, 3)) * 10.0 ** rng.integers(-6, 2, size=(4, 1, 1)))
    ref = c9.sum(axis=(1, 2))
    ok = True
    for n_ in range(4):
        ok &= _polynomial_roundoff_ok(ref[n_], [(value,) for value in c9[n_].ravel()], 9)
    if not ok:
        bad.append("9-element sum violates its represented-input reduction error bound")
    if any(
        float(value) != 0.0
        for value in (
            np.min(np.array([0.0, -0.0])),
            np.min(np.array([-0.0, 0.0])),
            np.array([[0.0, 0.0, -0.0]] * 3).min(),
        )
    ):
        bad.append("zero minimum reductions changed their numerical value")
    if not (
        math.isnan(float(np.clip(0.5, np.nan, 1.0)))
        and math.isnan(float(np.clip(0.5, 0.0, np.nan)))
    ):
        bad.append("clip with a NaN bound is not NaN")
    M = rng.standard_normal((4, 3))
    t3 = rng.standard_normal(3)
    ref = M @ t3
    if not all(
        _polynomial_roundoff_ok(ref[r_], [(M[r_, j], t3[j]) for j in range(3)], 6)
        for r_ in range(4)
    ):
        bad.append("(m,3)@(3,) violates its product/reduction error bound")
    Ng = rng.standard_normal((5, 5, 4))
    P4 = rng.standard_normal((4, 3)) * 1e-3
    ref = Ng @ P4
    if not all(
        _polynomial_roundoff_ok(ref[i, j, d], [(Ng[i, j, k], P4[k, d]) for k in range(4)], 8)
        and _polynomial_roundoff_ok(
            seq_from0([Ng[i, j, k] * P4[k, d] for k in range(4)]),
            [(Ng[i, j, k], P4[k, d]) for k in range(4)],
            8,
        )
        for i in range(5)
        for j in range(5)
        for d in range(3)
    ):
        bad.append("(g,g,4)@(4,3) violates its product/reduction error bound")
    for m_ in (3, 4, 5):
        w_ = rng.random(m_)
        Xm = rng.standard_normal((m_, 3)) * 1e-3
        ref = w_ @ Xm
        # An m-term dot has componentwise gamma_m error, including fused
        # multiply-add or a reduction tree. Qualify each implementation
        # against the ORIGINAL represented inputs, not against the other's
        # bits.
        if not all(
            _polynomial_roundoff_ok(ref[d], [(w_[a], Xm[a, d]) for a in range(m_)], m_)
            and _polynomial_roundoff_ok(
                seq_from0([w_[a] * Xm[a, d] for a in range(m_)]),
                [(w_[a], Xm[a, d]) for a in range(m_)],
                m_,
            )
            for d in range(3)
        ):
            bad.append(
                f"(m,)@(m,3) (m={int(m_)}) violates its represented-input weighted-point bound"
            )
    return bad


def _norm3_of_values(v: npt.ArrayLike) -> np.floating[Any]:
    """Return np.linalg.norm of a 3-vector as a function of its VALUES."""
    return np.linalg.norm(np.array(v, dtype=float))


def _eval_face_python(
    pts: npt.NDArray[np.float64],
    normal: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
    xi_eta0: npt.NDArray[np.float64] | None,
    d2_hint: float | None,
) -> _FaceResult:
    """Call the reference exact helper on an ORDERED face."""
    _v, w, n_use, x_closest, gap_signed, dip, dist2, xieta = _cg.face_closest_eval(
        list(range(len(pts))), pts, normal, x, xi_eta0=xi_eta0, assume_ordered=True, d2_hint=d2_hint
    )
    return w, n_use, x_closest, gap_signed, dip, dist2, xieta


def _select_hybrid_batched_python(
    pts_flat: npt.NDArray[np.float64],
    cand_off: npt.NDArray[np.int64],
    normals: npt.NDArray[np.float64],
    node_off: npt.NDArray[np.int64],
    cands: npt.NDArray[np.int64],
    lane_d2: npt.NDArray[np.float64],
    lane_delta: npt.NDArray[np.float64],
    me_cand: npt.NDArray[np.float64] | None,
    hyst_face: npt.NDArray[np.int64],
    hyst: float,
    X: npt.NDArray[np.float64],
    xi_eta0: npt.NDArray[np.float64],
    has_xieta0: npt.NDArray[np.bool_],
    *,
    enabled: npt.NDArray[np.bool_] | None = None,
    lane_lower: npt.NDArray[np.float64] | None = None,
    evidence: npt.NDArray[np.int64] | None = None,
) -> tuple[npt.NDArray[Any], ...]:
    return _cs.select_hybrid_batched_reference(
        pts_flat,
        cand_off,
        normals,
        node_off,
        cands,
        lane_d2,
        lane_delta,
        me_cand,
        hyst_face,
        hyst,
        X,
        xi_eta0,
        has_xieta0,
        eval_face=_eval_face_python,
        enabled=enabled,
        lane_lower=lane_lower,
        evidence=evidence,
    )


def python_kernels() -> ContactKernels:
    return ContactKernels(
        name="python",
        source_sha256="",
        threads=1,
        face_closest_eval=_cg.face_closest_eval,
        geometry_fd_rows=_cg.geometry_fd_rows,
        contact_law_batch=_law.law_batch,
        scatter_pair_forces=_law.scatter_pair_forces,
        centroid_candidates=_rev.centroid_candidates,
        face_group_geometry=_cs.fast_face_group_geometry,
        forward_owner_geometry=_cs.forward_owner_geometry,
        forward_owner_precompute=None,
        owner_groups=owner_groups,
        screen_forward_candidates=_cs.screen_forward_candidates,
        reverse_quad_eval=_rev.reverse_quad_eval,
        exact_reverse_quads=_rev.exact_reverse_quads,
        select_hybrid_batched=_select_hybrid_batched_python,
        quad_closest_eval=_cs.fast_quad_closest_eval,
        convex_on_patches=_cg.cp_convex_on_patches,
        patch_lower_bound=_cg.cp_patch_lower_bound,
        hex_validity=_gv.hex_validity,
        wedge_validity=_gv.wedge_validity,
        tet_validity=_gv.tet_validity,
        cell_validity=_gv.cell_validity,
        cell_witness=_gv.cell_witness,
        cell_validity_carried=None,
        quad_face_validity=_gv.quad_face_validity,
        hex_certificate=_gv.hex_certificate,
        wedge_certificate=_gv.wedge_certificate,
        tet_certificate=_gv.tet_certificate,
        triangle_face_validity=_gv.triangle_face_validity,
        slip_transport=_cst.slip_transport,
        pair_material_point=_cst.pair_material_point,
        cell_layers=_cg.cell_layers,
        candidate_geometry=_cst.candidate_geometry,
        polygon_normal_newell=_cg.polygon_normal_newell,
        pair_force_map=_cl.pair_force_map,
        nodal_work=_cl.nodal_force_work,
        cross3=np.cross,
        norm3=_norm3_of_values,
        quad_closest_robust=_cg.quad_closest_robust,
        certify_global=_cg._cp_certify_global,
        bilinear_quad_eval_3d=_cg.bilinear_quad_eval_3d,
        convex_exterior_repair=_cg.cp_convex_exterior_repair,
        convex_on_patch=_cg.cp_convex_on_patch,
        edge_param=_cg.cp_edge_param,
        free_hessian_min=_cg.cp_free_hessian_min,
        projected_kkt=_cg.cp_projected_kkt,
        surface_point=_cg.cp_surface_point,
        aabb_index=AABBIndex,
        pack_candidate_reply=pack_candidate_reply,
        remap_candidates=remap_candidates,
    )


@runtime_checkable
class _NativeGeometry(Protocol):
    """Positional interfaces of the compiled geometry and pair helpers.

    Construction checks the exported names. The signatures describe the
    binding layer, before the wrappers supply defaults and update counters.
    """

    face_closest_eval: Callable[
        [_F64, npt.ArrayLike, npt.ArrayLike, _Param | None, float | None, bool, _Stats], _FaceResult
    ]
    unordered_face_eval: Callable[
        [list[int], _F64, npt.ArrayLike, npt.ArrayLike, _Param | None, float | None, bool, _Stats],
        _OrderedFace,
    ]
    quad_closest_eval_batched: Callable[[_F64, _F64, _F64, _F64, _F64, int], _BatchResult]
    geometry_fd_rows: Callable[
        [_F64, _F64, _F64, float, _F64, _Param | None, float, _Stats, dict[str, int]], _F64 | None
    ]
    convex_on_patches: Callable[[_F64, _F64], _Mask]
    patch_lower_bound: Callable[[_F64, _F64, int], _F64]

    hex_validity: Callable[[_F64, _F64, int, float], _Validity]
    wedge_validity: Callable[[_F64, _F64, int, float], _Validity]
    tet_validity: Callable[[_F64, _F64, float], _Validity]
    hex_certificate: Callable[[_F64, _F64, int, float], _Certificate]
    wedge_certificate: Callable[[_F64, _F64, int, float], _Certificate]
    tet_certificate: Callable[[_F64, _F64, float], _Certificate]
    quad_face_validity: Callable[[_F64, float], _I64]
    triangle_face_validity: Callable[[_F64, float], _I64]

    slip_transport: Callable[[_F64, _F64, _F64], _F64]
    pair_material_point: Callable[[_F64, list[int], _F64], _F64 | None]
    cell_layers: Callable[[_F64, _F64], tuple[float, ...]]
    candidate_geometry: Callable[[_F64, _I64, _F64, _F64, list[float]], tuple[_F64, _F64] | None]
    polygon_normal_newell: Callable[[_F64], _F64]
    pair_force_map: Callable[[int, _I64, _F64, _F64], dict[int, _F64]]
    nodal_work: Callable[[Mapping[int, _F64], _F64], float]
    cross3: Callable[[npt.ArrayLike, npt.ArrayLike], _F64]
    norm3: Callable[[npt.ArrayLike], float]

    quad_closest_robust: Callable[
        [_F64, _F64, int, int, bool, int | None, _Param | None, _Stats],
        tuple[float, float, float, bool],
    ]
    certify_global: Callable[
        [_F64, _F64, float, float, float, float, float, int, int, _F64 | None],
        tuple[bool, float, float, float, int],
    ]
    bilinear_quad_eval_3d: Callable[
        [_F64, _F64, float, float, int, float | None, bool, _Stats], _QuadResult
    ]
    convex_exterior_repair: Callable[
        [_F64, _F64, float, float, int, _Stats], tuple[float, float, bool]
    ]
    convex_on_patch: Callable[[_F64, _F64], bool]
    edge_param: Callable[[_F64], _Param]
    free_hessian_min: Callable[[_F64, _F64, float, float, bool, bool], _Hessian]
    projected_kkt: Callable[[_F64, _F64, float, float, float], bool]
    surface_point: Callable[[_F64, float, float], tuple[_F64, _F64]]


def _geometry_services(module: object) -> _NativeGeometry:
    if not isinstance(module, _NativeGeometry):
        raise RuntimeError("contact native module lacks required geometry services")
    return module


def cpp_kernels(threads: int = 1) -> ContactKernels:
    """Return native services with source-stamp and arithmetic self-checks.

    Local arithmetic batch sizes may differ across mesh partitions. The
    distributed_contact member constructs a collective MPI controller;
    its setup/evaluation must be entered by the complete communicator.
    """
    from imppy.cpp._native_layout import verify_native_bundle

    verify_native_bundle(_CPP_MODULE, cpp_source_sha256())
    try:
        ext = importlib.import_module(_CPP_MODULE)
    except ImportError as e:
        raise RuntimeError(
            "execution.use_cpp is true but the extension imppy.contact.cpp._contact_cpp "
            f"cannot be imported ({e}). Build it with make native, or set the flag false "
            "(IMPY_USE_CPP=0)."
        ) from e
    want = cpp_source_sha256()
    have = str(getattr(ext, "SOURCE_SHA256", ""))
    if have != want:
        raise RuntimeError(
            "the contact C++ extension was built from other sources (built "
            f"{have[:12] or 'unhashed'}, on disk {want[:12]}; the stamp covers the C++ "
            "sources, the build flags and the Python reference modules): rebuild with "
            "make native. REFUSING rather than running a stale build: the flag promises "
            "the actual sources on disk."
        )
    bad = check_transcribed_constants(ext)
    if bad:
        raise RuntimeError(
            "the contact C++ extension's transcribed constants disagree with the Python modules: "
            + "; ".join(bad)
        )
    bad = arithmetic_self_test(ext)
    if bad:
        raise RuntimeError(
            f"contact numerical runtime qualification failed (numpy {np.__version__}): "
            f"{'; '.join(bad)}"
        )
    # The dict OBJECT is captured once: the reference reads and writes this
    # same object, and no site rebinds the module name (the passive-search
    # restores use .update(); isolated_geometry_stats.clear()/.update()). A
    # future `_CP_STATS = {...}` rebinding would detach the extension's
    # counters.
    stats = _cg._CP_STATS
    ops = _geometry_services(ext)

    def face_closest_eval(
        face_verts: list[int],
        face_pts3: npt.ArrayLike,
        face_normal: list[float] | _F64,
        x_point3: list[float] | _F64,
        xi_eta0: _Param | None = None,
        assume_ordered: bool = True,
        d2_hint: float | None = None,
        local_only: bool = False,
    ) -> _OrderedFace:
        # Layout validation is I/O; ordering and closest-point evaluation
        # form one native call, including the installed runtime's native
        # PCA.
        pts = np.asarray(face_pts3, dtype=float)
        nv_face = len(face_verts)
        if nv_face < 3 or pts.ndim != 2 or pts.shape != (nv_face, 3):
            # The Python line dispatches on len(face_verts) and the C++ on
            # the point count; a malformed face (fewer than three vertices,
            # or a vertex count that is not the point count) goes to the
            # reference, which answers or raises as it always did.
            return _cg.face_closest_eval(
                face_verts,
                face_pts3,
                face_normal,
                x_point3,
                xi_eta0=xi_eta0,
                assume_ordered=assume_ordered,
                d2_hint=d2_hint,
                local_only=local_only,
            )
        if not assume_ordered:
            return ops.unordered_face_eval(
                face_verts, pts, face_normal, x_point3, xi_eta0, d2_hint, local_only, stats
            )
        verts_ord: list[int | np.int64] = list(face_verts)
        w, n_use, x_closest, gap_signed, dip, dist2, xieta = ops.face_closest_eval(
            pts, face_normal, x_point3, xi_eta0, d2_hint, local_only, stats
        )
        return verts_ord, w, n_use, x_closest, gap_signed, dip, dist2, xieta

    def quad_closest_eval(
        Q: _F64,
        N3: _F64,
        X: _F64,
        xi: _F64,
        eta: _F64,
        max_it: int = 10,
    ) -> _BatchResult:
        return ops.quad_closest_eval_batched(Q, N3, X, xi, eta, int(max_it))

    def geometry_fd_rows(
        x_slave: _F64,
        verts: _F64,
        n_ref: _F64,
        A_eff_ref: float | np.float64,
        force_ref: _F64,
        xieta_ref: tuple[float, float] | None = None,
    ) -> _F64 | None:
        pts = np.asarray(verts, dtype=float)
        if pts.shape[0] < 3 or A_eff_ref <= _cg._FD_MIN_AREA:
            return None
        normal, force = np.asarray(n_ref, dtype=float), np.asarray(force_ref, dtype=float)
        # Preserve the caller's NumPy dot semantics even for offset normal
        # views. Only this one reference-force split remains outside C++.
        fn = float(np.dot(force, normal))
        ft = force - fn * normal
        return ops.geometry_fd_rows(
            x_slave,
            pts,
            normal,
            fn,
            ft,
            xieta_ref,
            float(np.cbrt(np.finfo(float).eps)),
            stats,
            _cg._FD_STATS,
        )

    def convex_on_patches(Q4: _F64, X: _F64) -> _Mask:
        return ops.convex_on_patches(Q4, X)

    def patch_lower_bound(Q4: _F64, X: _F64, levels: int = 2) -> _F64:
        if int(levels) < 0 or int(levels) > 20:
            return _cg.cp_patch_lower_bound(
                Q4, X, levels
            )  # the reference answers, raises, or runs out of memory
        return ops.patch_lower_bound(Q4, X, int(levels))

    def hex_validity(
        X: npt.ArrayLike, ref: npt.ArrayLike, max_depth: int = 3, min_ratio: float = _gv.EPS_J
    ) -> _Validity:
        X = np.asarray(X, dtype=float)
        if X.shape[0] == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        return ops.hex_validity(X, np.asarray(ref, dtype=float), int(max_depth), float(min_ratio))

    def wedge_validity(
        X: npt.ArrayLike, ref: npt.ArrayLike, max_depth: int = 3, min_ratio: float = _gv.EPS_J
    ) -> _Validity:
        X = np.asarray(X, dtype=float)
        if X.shape[0] == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        return ops.wedge_validity(X, np.asarray(ref, dtype=float), int(max_depth), float(min_ratio))

    def tet_validity(X: _F64, ref: _F64, min_ratio: float = _gv.EPS_J) -> _Validity:
        X = np.asarray(X, dtype=float)
        if X.shape[0] == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        return ops.tet_validity(X, np.asarray(ref, dtype=float), float(min_ratio))

    def hex_certificate(
        X: _F64,
        ref: _F64,
        max_depth: int = 3,
        min_ratio: float = _gv.EPS_J,
    ) -> _Certificate:
        X = np.asarray(X, dtype=float)
        if X.shape[0] == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0), np.zeros(0)
        return ops.hex_certificate(
            X, np.asarray(ref, dtype=float), int(max_depth), float(min_ratio)
        )

    def wedge_certificate(
        X: _F64,
        ref: _F64,
        max_depth: int = 3,
        min_ratio: float = _gv.EPS_J,
    ) -> _Certificate:
        X = np.asarray(X, dtype=float)
        if X.shape[0] == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0), np.zeros(0)
        return ops.wedge_certificate(
            X, np.asarray(ref, dtype=float), int(max_depth), float(min_ratio)
        )

    def tet_certificate(X: _F64, ref: _F64, min_ratio: float = _gv.EPS_J) -> _Certificate:
        X = np.asarray(X, dtype=float)
        if X.shape[0] == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0), np.zeros(0)
        return ops.tet_certificate(X, np.asarray(ref, dtype=float), float(min_ratio))

    def quad_face_validity(P: npt.ArrayLike, degeneracy_eps: float) -> _I64:
        P = np.asarray(P, dtype=float)
        if P.shape[0] == 0:
            return np.zeros(0, dtype=np.int64)
        return ops.quad_face_validity(P, float(degeneracy_eps))

    def triangle_face_validity(P: npt.ArrayLike, degeneracy_eps: float) -> _I64:
        P = np.asarray(P, dtype=float)
        if P.shape[0] == 0:
            return np.zeros(0, dtype=np.int64)
        return ops.triangle_face_validity(P, float(degeneracy_eps))

    def slip_transport(
        s_prev: _F64,
        n_prev: _F64,
        n_cur: _F64,
    ) -> _F64:
        return ops.slip_transport(s_prev, n_prev, n_cur)

    def pair_material_point(weights: _F64, verts: list[int], cur_coords: _F64) -> _F64 | None:
        try:
            return ops.pair_material_point(weights, verts, cur_coords)
        except (TypeError, ValueError, OverflowError):
            # an input the binding cannot read (a string, a ragged list, a
            # non-numeric dtype): the reference answers, None or otherwise
            return _cst.pair_material_point(weights, verts, cur_coords)

    def cell_layers(face_pts: _F64, cell_pts: _F64) -> tuple[float, ...]:
        try:
            return tuple(ops.cell_layers(face_pts, cell_pts))
        except (TypeError, ValueError, OverflowError):
            return _cg.cell_layers(
                face_pts, cell_pts
            )  # an input the binding cannot read: the reference answers

    def candidate_geometry(
        weights: _F64,
        verts: _I64,
        normal: _F64,
        cur_coords: _F64,
        extra_finite: Iterable[float] = (),
    ) -> tuple[_F64, _F64] | None:
        try:
            extra = [float(e) for e in extra_finite]
        except (TypeError, ValueError, OverflowError):
            # A failed conversion may already have consumed the bad item.
            return None
        try:
            return ops.candidate_geometry(weights, verts, normal, cur_coords, extra)
        except (TypeError, ValueError, OverflowError):
            return _cst.candidate_geometry(weights, verts, normal, cur_coords, extra_finite=extra)

    def polygon_normal_newell(pts: npt.ArrayLike) -> _F64:
        return ops.polygon_normal_newell(np.asarray(pts, dtype=float))

    def pair_force_map(
        slave: int,
        verts: _I64,
        weights: _F64,
        force_slave: _F64,
    ) -> dict[int, _F64]:
        return ops.pair_force_map(int(slave), verts, weights, np.asarray(force_slave, dtype=float))

    def nodal_work(force_map: Mapping[int, _F64], du_nodes: _F64) -> float:
        return ops.nodal_work(force_map, du_nodes)

    def cross3(a: npt.ArrayLike, b: npt.ArrayLike) -> _F64:
        return ops.cross3(a, b)

    def norm3(v: npt.ArrayLike) -> float:
        return ops.norm3(v)

    def quad_closest_robust(
        P: _F64,
        x: _F64,
        grid: int = 17,
        max_it: int = 80,
        certify: bool = True,
        cert_max_boxes: int | None = None,
        start: _Param | None = None,
    ) -> tuple[float, float, float, bool]:
        if int(grid) < 2:
            # below two samples the Python line raises IndexError,
            # ValueError, or returns a value when no certificate is asked:
            # the reference decides, the mirror does not guess
            return _cg.quad_closest_robust(
                P,
                x,
                grid=grid,
                max_it=max_it,
                certify=certify,
                cert_max_boxes=cert_max_boxes,
                start=start,
            )
        return ops.quad_closest_robust(
            P,
            x,
            int(grid),
            int(max_it),
            bool(certify),
            None if cert_max_boxes is None else int(cert_max_boxes),
            start,
            stats,
        )

    def certify_global(
        P: npt.ArrayLike,
        x: npt.ArrayLike,
        U: float,
        xi_u: float,
        eta_u: float,
        rtol: float = _cg._CP_CERT_RTOL,
        atol: float = 0.0,
        max_boxes: int = _cg._CP_CERT_MAX_BOXES,
        max_levels: int = 40,
        boxes0: npt.ArrayLike | None = None,
    ) -> tuple[bool, float, float, float, int]:
        # the reference's signature and return (ok, U, xi, eta, n_boxes);
        # kernels.hpp certify_global computes with no BLAS call, so the
        # witness's certificate is the same bits across BLAS
        # configurations. An input the binding cannot read -- P not (4, 3),
        # x not (3,), boxes0 not (nb, 4), a budget that is not a finite
        # number, a level count that is not an integer -- goes to the
        # reference, which answers or raises as it always did (the sibling
        # wrappers' rule); int(max_boxes) of a finite budget is exact:
        # n_boxes is an integer
        P_ = np.asarray(P, dtype=float)
        x_ = np.asarray(x, dtype=float)
        b_ = None if boxes0 is None else np.asarray(boxes0, dtype=float)
        try:
            budget = float(max_boxes)
        except (TypeError, ValueError):
            budget = float("nan")
        if (
            P_.shape != (4, 3)
            or x_.shape != (3,)
            or (b_ is not None and (b_.ndim != 2 or b_.shape[1] != 4))
            or not np.isfinite(budget)
            or isinstance(max_levels, bool)
            or not isinstance(max_levels, (int, np.integer))
        ):
            return _cg._cp_certify_global(
                P,
                x,
                U,
                xi_u,
                eta_u,
                rtol=rtol,
                atol=atol,
                max_boxes=max_boxes,
                max_levels=max_levels,
                boxes0=boxes0,
            )
        return ops.certify_global(
            np.ascontiguousarray(P_),
            np.ascontiguousarray(x_),
            float(U),
            float(xi_u),
            float(eta_u),
            float(rtol),
            float(atol),
            int(budget),
            int(max_levels),
            None if b_ is None else np.ascontiguousarray(b_),
        )

    def bilinear_quad_eval_3d(
        pts3_ord: _F64,
        x3: _F64,
        xi0: float = 0.0,
        eta0: float = 0.0,
        max_it: int = 10,
        d2_hint: float | None = None,
        local_only: bool = False,
    ) -> _QuadResult:
        return ops.bilinear_quad_eval_3d(
            pts3_ord, x3, float(xi0), float(eta0), int(max_it), d2_hint, bool(local_only), stats
        )

    def convex_exterior_repair(
        P: _F64,
        x: _F64,
        xi_e: float,
        eta_e: float,
        max_it: int = 80,
    ) -> tuple[float, float, bool]:
        return ops.convex_exterior_repair(P, x, float(xi_e), float(eta_e), int(max_it), stats)

    def convex_on_patch(P: _F64, x: _F64) -> bool:
        return ops.convex_on_patch(P, x)

    def edge_param(w_edge: npt.ArrayLike) -> _Param:
        return ops.edge_param(np.asarray(w_edge, dtype=float))

    def free_hessian_min(
        P: _F64,
        x: _F64,
        xi: float,
        eta: float,
        fix_xi: bool = False,
        fix_eta: bool = False,
    ) -> _Hessian:
        return ops.free_hessian_min(P, x, float(xi), float(eta), bool(fix_xi), bool(fix_eta))

    def projected_kkt(
        P: _F64,
        x: _F64,
        xi: float,
        eta: float,
        tol_rel: float = 1e-6,
    ) -> bool:
        return ops.projected_kkt(P, x, float(xi), float(eta), float(tol_rel))

    def surface_point(P: _F64, xi: float, eta: float) -> tuple[_F64, _F64]:
        return ops.surface_point(P, float(xi), float(eta))

    _name = "cpp"
    # OpenMP over the lanes: the count follows the configuration
    # (output.threads per rank); the bits do not depend on it (build
    # certificate at 1 and 4)
    ext.set_threads(int(threads))
    return ContactKernels(
        name=_name,
        source_sha256=have,
        threads=int(threads),
        face_closest_eval=face_closest_eval,
        quad_closest_eval=quad_closest_eval,
        geometry_fd_rows=geometry_fd_rows,
        contact_law_batch=lambda *args, **kwargs: _law.ContactLawBatch(
            *ext.contact_law_batch(*args, **kwargs)
        ),
        contact_step=lambda *args: _law.evaluate_local(ext, *args),
        nodal_volume_scale=ext.NodalVolumeScale,
        face_shares=ext.SlaveFaceShares,
        forward_topology=ext.ForwardTopology,
        feature_topology=ext.FeatureTopology,
        forward_selection=lambda *args: ext.forward_selection(*args, stats, threads),
        distributed_contact=ext.NativeDistributedContact,
        contact_lifecycle=lambda state, *args: ext.close_contact_topology(
            _cst.native_history(state, ext), *args
        ),
        scatter_pair_forces=ext.scatter_pair_forces,
        centroid_candidates=ext.centroid_candidates,
        face_group_geometry=ext.face_group_geometry,
        forward_owner_geometry=ext.forward_owner_geometry,
        forward_owner_precompute=ext.forward_owner_precompute,
        owner_groups=ext.owner_groups,
        screen_forward_candidates=ext.screen_forward_candidates,
        reverse_quad_eval=ext.reverse_quad_eval,
        exact_reverse_quads=lambda *a, **kw: ext.exact_reverse_quads(*a, **kw, stats=stats),
        select_hybrid_batched=lambda *a, **kw: ext.select_hybrid_batched(*a, **kw, stats=stats),
        convex_on_patches=convex_on_patches,
        patch_lower_bound=patch_lower_bound,
        hex_validity=hex_validity,
        wedge_validity=wedge_validity,
        tet_validity=tet_validity,
        hex_certificate=hex_certificate,
        wedge_certificate=wedge_certificate,
        tet_certificate=tet_certificate,
        cell_validity=ext.cell_validity,
        cell_witness=ext.cell_witness,
        cell_validity_carried=ext.cell_validity_carried,
        quad_face_validity=quad_face_validity,
        triangle_face_validity=triangle_face_validity,
        slip_transport=slip_transport,
        pair_material_point=pair_material_point,
        cell_layers=cell_layers,
        candidate_geometry=candidate_geometry,
        polygon_normal_newell=polygon_normal_newell,
        pair_force_map=pair_force_map,
        nodal_work=nodal_work,
        cross3=cross3,
        norm3=norm3,
        quad_closest_robust=quad_closest_robust,
        certify_global=certify_global,
        bilinear_quad_eval_3d=bilinear_quad_eval_3d,
        convex_exterior_repair=convex_exterior_repair,
        convex_on_patch=convex_on_patch,
        edge_param=edge_param,
        free_hessian_min=free_hessian_min,
        projected_kkt=projected_kkt,
        surface_point=surface_point,
        aabb_index=ext.AABBIndex,
        pack_candidate_reply=ext.pack_candidate_reply,
        remap_candidates=ext.remap_candidates,
    )


def select_contact_kernels(cfg: Config, *, comm: Intracomm | None = None) -> ContactKernels:
    """Select locally, or agree at startup on the supplied communicator."""
    from imppy.mpi.distributed import select_rank_local_kernels

    return select_rank_local_kernels(
        cfg,
        lambda: (
            cpp_kernels(threads=int(cfg.output.threads))
            if cfg.kernels.use_cpp
            else python_kernels()
        ),
        "contact",
        comm=comm,
    )
