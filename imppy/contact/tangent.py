"""Analytic positive comparison for the loaded nodal friction connection.

This module uses analytic derivatives, without finite differences or
force-Jacobian eigensolves. Optional corner_force/dt_composite geometry
rows in contact.nts use a separate finite-difference stencil. The normal
spring comparison retains physical negative curvature; these local
coefficient bounds are not a general nonlinear trajectory stability
theorem.
"""

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.contact.geometry import material_residual, smooth_tangent_multiplier
from imppy.contact.law import (
    _norm_upper,
    damping_norm_bound,
    friction_bound_coupled,
    material_spin_jacobian,
    nodal_tangent_map,
    oscillator_step,
    pair_oscillator_step,
)
from imppy.contact.law import _positive_product_up as mul
from imppy.contact.law import _positive_sum_up as add

if TYPE_CHECKING:
    from imppy.contact.kernels import ContactKernels
    from imppy.contact.law import ContactLawPoint, FrictionIncrementData, PreparedContactPoint

    _ChartData = tuple[
        tuple[npt.NDArray[np.float64], ...],
        npt.NDArray[np.float64],
        list[
            tuple[
                tuple[npt.NDArray[np.float64], ...],
                tuple[npt.NDArray[np.float64], ...],
                tuple[npt.NDArray[np.float64], ...],
                float,
            ]
        ],
        dict[str, Any] | None,
    ]

CONTACT_FRICTION_TRANSPORT_UNRESOLVED = "CONTACT_FRICTION_TRANSPORT_UNRESOLVED"


@dataclass(slots=True)
class ContactGeometry:
    """Endpoint geometry and derivative caches for one Python contact call.

    The coordinates, completed increment and velocity are borrowed inputs.
    Cached charts and spins are temporary; no cache belongs to persistent
    engagement or slip history. Admission validates a damped chart before
    changing history, then response and comparison reuse that same chart.
    """

    coordinates: np.ndarray
    velocity: np.ndarray
    increment: np.ndarray
    previous_coordinates: np.ndarray | None
    mass: np.ndarray
    stride: int
    kernels: "ContactKernels"
    mu: float
    kt: float
    spring_only: bool
    spins: (
        dict[
            tuple[int, ...],
            tuple[tuple[int, ...], npt.NDArray[np.float64], npt.NDArray[np.float64]],
        ]
        | None
    ) = field(init=False)
    geometry: dict[tuple[int, ...], dict[str, Any]] = field(default_factory=dict, init=False)
    charts: "dict[tuple[int, tuple[int, ...]], tuple[_ChartData, int]]" = field(
        default_factory=dict, init=False
    )
    chart_differentials: "dict[tuple[int, tuple[int, ...]], _ChartNorms]" = field(
        default_factory=dict, init=False
    )

    def __post_init__(self) -> None:
        self.spins = {} if self.mu > 0.0 else None

    def prepare_chart(
        self,
        node: int,
        vertices: Sequence[int | np.int64],
        weights: npt.ArrayLike,
        xieta: tuple[float, ...] | None,
        *,
        damped: bool = False,
    ) -> None:
        if (self.mu > 0.0 and self.kt > 0.0) or damped:
            key = (int(node), tuple(int(v) for v in vertices))
            if key not in self.charts:
                self.charts[key] = prepare_closest_chart(
                    vertices, weights, self.coordinates, node, xieta
                )
            if damped and key not in self.chart_differentials:
                self.chart_differentials[key] = _differentiate_chart(self.charts[key][0])

    def regular_geometry(
        self,
        node: int,
        vertices: Sequence[int | np.int64],
        weights: Sequence[float] | npt.NDArray[np.float64],
        xieta: tuple[float, ...] | None,
        outward: npt.ArrayLike,
    ) -> tuple[npt.NDArray[np.float64], float] | None:
        if not strict_interior_chart(weights, xieta):
            return None
        key = (int(node), tuple(int(v) for v in vertices))
        if key not in self.charts:
            self.charts[key] = prepare_closest_chart(
                vertices, weights, self.coordinates, node, xieta
            )
        value = regular_interior_geometry(self.charts[key], outward)
        if value is not None and value[1] < 0.0:
            raise ValueError("strict-interior normal depth contradicts admitted contact side")
        return value

    def complete_bounds(
        self,
        point: "PreparedContactPoint",
        law: "ContactLawPoint",
        spin: tuple[tuple[int, ...], npt.NDArray[np.float64], npt.NDArray[np.float64]] | None,
        kn: float,
        kt: float,
        damping: float,
        coupled: bool,
    ) -> tuple[list[int], list[float], list[float], float]:
        if self.mu > 0.0 and kt > 0.0 and point.history is None:
            raise RuntimeError("friction pair lost completed-interval kinematics")
        history_spin = None
        if point.history is not None and point.history.anchors is not None and np.any(point.slip0):
            anchors = tuple(int(v) for v in point.history.anchors)
            history_spin = self.spins.get(anchors)  # type: ignore[union-attr]
            if history_spin is None:
                history_spin = material_spin_jacobian(anchors, self.coordinates)
                self.spins[anchors] = history_spin  # type: ignore[index]
        return complete_dual_bounds(
            point,
            law,
            self.coordinates,
            spin,
            self.mass,
            kn,
            kt,
            damping,
            self.mu,
            coupled,
            self.spring_only,
            self.geometry,
            self.charts,
            increment=self.increment,
            history_spin=history_spin,
            velocity=np.asarray(self.velocity).reshape(3, self.stride).T if damping > 0.0 else None,
            chart_differential_cache=self.chart_differentials,
            previous_coordinates=self.previous_coordinates,
        )

    def tangent(
        self,
        point: "PreparedContactPoint",
        law: "ContactLawPoint",
        *,
        relative: npt.NDArray[np.float64] | None = None,
    ) -> tuple[
        dict[int, npt.NDArray[np.float64]] | None,
        tuple[tuple[int, ...], npt.NDArray[np.float64], npt.NDArray[np.float64]] | None,
    ]:
        if self.spins is None:
            return None, None
        anchor_ids, frame = point.material_basis()
        anchors = tuple(int(v) for v in anchor_ids)
        spin = self.spins.get(anchors)
        if spin is None:
            spin = material_spin_jacobian(anchors, self.coordinates, frame)
            self.spins[anchors] = spin
        if relative is None:
            relative = -material_residual(
                self.coordinates[np.asarray(point.vertices, dtype=int)],
                point.weights,
                point.position,
            )
        return nodal_tangent_map(
            self.kernels, point.node, point.vertices, point.weights, law.friction, relative, spin
        ), spin


@dataclass(slots=True)
class ContactStepBounds:
    """Comparison rows owned by one Python contact evaluation, either role.

    Admission and history updates happen before ``add_pair``. This stage
    only accumulates stiffness/damping rows and timestep evidence; it never
    changes pair histories, forces or material state. ``complete_bounds``
    supplies the established chart/history-dependent comparison for a
    prepared pair.

    Arrays are fresh per evaluation. Contributions retain pair/vertex
    order, including repeated node IDs. ``finish`` adds the shared-node
    oscillator restriction after all pairs have contributed. Optional
    geometry rows keep their existing proxy semantics; they are not a
    moving-geometry proof.
    """

    stiffness: np.ndarray
    damping: np.ndarray
    mass: np.ndarray
    coordinates: np.ndarray
    kernels: "ContactKernels"
    mu: float
    tau_max: float
    use_tau: bool
    spring_only: bool
    speculative: bool
    include_geometry: bool
    dt_pair_min: float = field(default=1e9, init=False)
    geometry_failures: int = field(default=0, init=False)
    geometry_row_max: float = field(default=0.0, init=False)

    @classmethod
    def create(cls, vertices: int, **inputs: Any) -> "ContactStepBounds":
        return cls(np.zeros(vertices), np.zeros(vertices), **inputs)

    def add_pair(
        self,
        point: "PreparedContactPoint",
        law: "ContactLawPoint",
        *,
        normal_coefficient: float,
        tangential_coefficient: float,
        spin: object
        | tuple[tuple[int, ...], npt.NDArray[np.float64], npt.NDArray[np.float64]]
        | None,
        complete_bounds: Callable[
            ..., tuple[Sequence[int | np.int64], Sequence[float], Sequence[float], float]
        ],
    ) -> None:
        """Book one admitted pair without changing its numerical law."""
        coupled = friction_bound_coupled(
            law.friction,
            law.sliding,
            spring=law.spring,
            total_normal=law.total_normal,
            area=point.normal_stiffness,
            mu=self.mu,
            tau_max=self.tau_max,
            use_tau=self.use_tau,
            spring_only=self.spring_only,
            speculative=self.speculative,
        )
        if (
            spin is not None
            or law.normal_damping_coefficient > 0.0
            or strict_interior_chart(point.weights, point.xieta)
        ):
            kn = normal_coefficient * point.normal_stiffness
            kt = tangential_coefficient * point.normal_stiffness
            if spin is None:
                kn = (
                    smooth_tangent_multiplier(
                        normal_coefficient, tangential_coefficient, self.mu, coupled
                    )
                    * point.normal_stiffness
                )
                kt = 0.0
            nodes, stiffness, damping, dt = complete_bounds(
                point, law, spin, kn, kt, law.normal_damping_coefficient, coupled
            )
            self.dt_pair_min = min(self.dt_pair_min, dt)
            for node, k, c in zip(nodes, stiffness, damping):
                self.stiffness[node] += k
                self.damping[node] += c
        else:
            tangent_multiplier = smooth_tangent_multiplier(
                normal_coefficient, tangential_coefficient, self.mu, coupled
            )
            k = tangent_multiplier * point.normal_stiffness
            c = damping_norm_bound(
                law.normal_damping_coefficient, self.mu, coupled, self.spring_only
            )
            self.dt_pair_min = min(
                self.dt_pair_min,
                pair_oscillator_step(point.node, point.vertices, point.weights, self.mass, k, c),
            )
            row_factor = 1.0 + sum(abs(float(w)) for w in point.weights)
            self.stiffness[point.node] += row_factor * k
            self.damping[point.node] += row_factor * c
            for index, node in enumerate(point.vertices):
                self.stiffness[node] += row_factor * abs(float(point.weights[index])) * k
                self.damping[node] += row_factor * abs(float(point.weights[index])) * c
        if self.include_geometry:
            rows = self.kernels.geometry_fd_rows(
                point.position,
                self.coordinates[np.asarray(point.vertices, dtype=np.int64)],
                point.normal,
                point.normal_stiffness,
                law.force,
                xieta_ref=(
                    point.xieta
                    if (point.xieta is not None and np.all(np.isfinite(point.xieta)))
                    else None
                ),
            )
            if rows is None:
                self.geometry_failures += 1
            else:
                self.geometry_row_max = max(self.geometry_row_max, float(np.max(rows)))
                self.stiffness[point.node] += float(rows[0])
                for index, node in enumerate(point.vertices):
                    self.stiffness[node] += float(rows[index + 1])

    def finish(self) -> float:
        """Include the summed rows at each positive-mass node."""
        for node in np.flatnonzero((self.stiffness > 0.0) | (self.damping > 0.0)):
            mass = float(self.mass[node])
            if mass > 0.0:
                self.dt_pair_min = min(
                    self.dt_pair_min,
                    oscillator_step(self.stiffness[node], self.damping[node], mass),
                )
        return self.dt_pair_min


def div(a: float, b: float) -> float:
    if not math.isfinite(b) or b <= 0.0:
        raise ValueError("nonregular contact geometry denominator")
    if a == 0.0:
        return 0.0
    value = math.nextafter(a / b, math.inf)
    if not math.isfinite(value):
        raise ValueError("nonfinite contact geometry bound")
    return value


def power_product(value: float, multiplier: float, power: int) -> float:
    """Outward value*multiplier*2**power without a large intermediate."""
    if value == 0.0 or multiplier == 0.0:
        return 0.0
    a, ea = math.frexp(float(value))
    b, eb = math.frexp(float(multiplier))
    try:
        out = math.ldexp(mul(a, b), ea + eb + int(power))
    except OverflowError:
        raise ValueError("nonfinite contact geometry bound") from None
    if not math.isfinite(out):
        raise ValueError("nonfinite contact geometry bound")
    return math.nextafter(out, math.inf)


def scaled_points(
    vertices: Sequence[int], coords: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], int]:
    points = np.asarray(coords)[list(vertices)].copy()
    points -= points[0].copy()
    maximum = float(np.max(np.abs(points)))
    if not math.isfinite(maximum) or maximum <= 0.0:
        raise ValueError("degenerate contact geometry extent")
    exponent = math.frexp(maximum)[1]
    normalized = np.ldexp(points, -exponent)
    if not np.all(np.isfinite(normalized)) or np.any((points != 0.0) & (normalized == 0.0)):
        raise ValueError("unresolved normalized contact geometry")
    return normalized, exponent


def frame_envelope(vertices: Sequence[int], coords: npt.ArrayLike) -> dict[str, Any]:
    """B norms and beta_jk >= ||dB_j/dx_k||F, in power-of-two length units.

    Uses D norm(y)=P/|y| and ||D² norm(y)[u,v]||<=3|u||v|/|y|².
    Newell's second derivative has Frobenius norm sqrt(6) for adjacent
    anchors and zero otherwise. Cache the m*m scalars for one endpoint.
    """
    points, exponent = scaled_points(vertices, coords)
    m = len(points)
    X = _coordinate_intervals(points)
    area = _interval_point(np.zeros(3))
    for j in range(m):
        area = _interval_add(
            area, _interval_cross(_interval_slice(X, j), _interval_slice(X, (j + 1) % m))
        )
    length, _ = _interval_norm_bounds(area)
    n = _interval_unit_vector(area)
    coefficient = np.array(
        (-0.25, 0.25, 0.25, -0.25) if m == 4 else (-1.0, 1.0, *([0.0] * (m - 2)))
    )
    e = _interval_slice(_interval_matmul(_interval_point(coefficient[None, :]), X), 0)
    s = _interval_dot(n, e)
    edge = _interval_subtract(e, _interval_multiply(s, n))
    edge_length, _ = _interval_norm_bounds(edge)
    if not length > 0.0 or not edge_length > 0.0:
        raise ValueError("degenerate contact material frame")
    an, at, aa, au, ds_norm = (np.empty(m) for _ in range(5))
    E, sabs = _interval_norm_upper(e), max(abs(float(s[0])), abs(float(s[1])))
    root2 = math.nextafter(math.sqrt(2.0), math.inf)
    for j in range(m):
        delta = _interval_subtract(_interval_slice(X, (j + 1) % m), _interval_slice(X, (j - 1) % m))
        aa[j] = an[j] = div(mul(root2, _interval_norm_upper(delta)), length)
        du = add(mul(root2, abs(coefficient[j])), mul(add(sabs, E), an[j]))
        au[j] = at[j] = div(du, edge_length)
        ds_norm[j] = add(mul(E, an[j]), abs(coefficient[j]))
    beta = np.empty((m, m))
    for j in range(m):
        for k in range(m):
            adjacency = abs(float(k == (j + 1) % m) - float(k == (j - 1) % m))
            nn = add(
                div(mul(adjacency, math.nextafter(math.sqrt(6.0), math.inf)), length),
                mul(3.0, mul(aa[j], aa[k])),
            )
            uu = mul(add(E, sabs), nn)
            uu = add(uu, add(mul(abs(coefficient[j]), an[k]), mul(abs(coefficient[k]), an[j])))
            uu = add(uu, add(mul(ds_norm[j], an[k]), mul(ds_norm[k], an[j])))
            tt = add(div(uu, edge_length), mul(3.0, mul(au[j], au[k])))
            beta[j, k] = add(
                add(mul(an[k], an[j]), nn), add(mul(add(mul(2.0, an[k]), at[k]), at[j]), tt)
            )
    return dict(
        vertices=tuple(int(v) for v in vertices),
        exponent=exponent,
        beta=beta,
        norm=np.array([math.nextafter(math.hypot(a, t), math.inf) for a, t in zip(an, at)]),
    )


# Interval operands are (lower, upper) arrays. Algebraic bounds use
# outward rounding; midpoint returns a representative value, not a bound.
def _interval_point(value: npt.ArrayLike) -> tuple[npt.NDArray[np.float64], ...]:
    """Return a zero-width interval of stored floats, without expansion."""
    value = np.asarray(value, dtype=float)
    return value, value


def _coordinate_intervals(points: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], ...]:
    """Enclose subtraction and power-two scaling of stored coordinates.

    Two outward ulps cover the two rounding operations, including a
    subnormal scaled result. A nonzero difference lost entirely during
    scaling refuses in scaled_points; equal-coordinate exact zeros keep
    their exact interval.
    """
    return (
        np.where(points == 0.0, 0.0, np.nextafter(np.nextafter(points, -math.inf), -math.inf)),
        np.where(points == 0.0, 0.0, np.nextafter(np.nextafter(points, math.inf), math.inf)),
    )


def _interval_add(
    a: tuple[float | npt.NDArray[np.float64], ...], b: tuple[float | npt.NDArray[np.float64], ...]
) -> tuple[npt.NDArray[np.float64], ...]:
    """Enclose interval addition with outward-rounded endpoints."""
    return np.nextafter(a[0] + b[0], -math.inf), np.nextafter(a[1] + b[1], math.inf)


def _interval_negate(
    a: tuple[npt.NDArray[np.float64], ...],
) -> tuple[npt.NDArray[np.float64], ...]:
    return -a[1], -a[0]


def _interval_subtract(
    a: tuple[float | npt.NDArray[np.float64], ...], b: tuple[npt.NDArray[np.float64], ...]
) -> tuple[npt.NDArray[np.float64], ...]:
    return _interval_add(a, _interval_negate(b))


def _interval_multiply(
    a: tuple[float | npt.NDArray[np.float64], ...], b: tuple[float | npt.NDArray[np.float64], ...]
) -> tuple[npt.NDArray[np.float64], ...]:
    """Enclose elementwise products, retaining exact zero factors."""
    products = np.array((a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]))
    lower, upper = products.min(axis=0), products.max(axis=0)
    zero = ((a[0] == 0.0) & (a[1] == 0.0)) | ((b[0] == 0.0) & (b[1] == 0.0))
    return np.where(zero, 0.0, np.nextafter(lower, -math.inf)), np.where(
        zero, 0.0, np.nextafter(upper, math.inf)
    )


def _interval_transpose(
    a: tuple[npt.NDArray[np.float64], ...],
) -> tuple[npt.NDArray[np.float64], ...]:
    return a[0].T, a[1].T


def _interval_slice(
    a: tuple[npt.NDArray[np.float64], ...], key: int | tuple[int | slice, ...]
) -> tuple[npt.NDArray[np.float64], ...]:
    return a[0][key], a[1][key]


def _interval_midpoint(a: tuple[npt.NDArray[np.float64], ...]) -> npt.NDArray[np.float64]:
    return 0.5 * a[0] + 0.5 * a[1]


def _interval_norm_upper(a: tuple[npt.NDArray[np.float64], ...]) -> float:
    return _norm_upper(np.maximum(np.abs(a[0]), np.abs(a[1])))


def _interval_matmul(
    a: tuple[npt.NDArray[np.float64], ...], b: tuple[npt.NDArray[np.float64], ...]
) -> tuple[npt.NDArray[np.float64], ...]:
    """Enclose matrix multiplication in the declared inner-index order."""
    rows, inner, columns = a[0].shape[0], a[0].shape[1], b[0].shape[1]
    out = _interval_point(np.zeros((rows, columns)))
    for k in range(inner):
        left, right = (
            _interval_slice(a, (slice(None), slice(k, k + 1))),
            _interval_slice(b, (slice(k, k + 1), slice(None))),
        )
        out = _interval_add(out, _interval_multiply(left, right))
    return out


def _interval_dot(
    a: tuple[npt.NDArray[np.float64], ...], b: tuple[npt.NDArray[np.float64], ...]
) -> tuple[npt.NDArray[np.float64], ...]:
    """Enclose a dot product in flat component order."""
    total = _interval_point(0.0)
    for i in range(a[0].size):
        total = _interval_add(
            total, _interval_multiply(_interval_slice(a, i), _interval_slice(b, i))
        )
    return total


def _interval_cross(
    a: tuple[npt.NDArray[np.float64], ...], b: tuple[npt.NDArray[np.float64], ...]
) -> tuple[npt.NDArray[np.float64], ...]:
    """Enclose the three Cartesian components of a cross product."""
    rows = [
        _interval_subtract(
            _interval_multiply(_interval_slice(a, j), _interval_slice(b, k)),
            _interval_multiply(_interval_slice(a, k), _interval_slice(b, j)),
        )
        for j, k in ((1, 2), (2, 0), (0, 1))
    ]
    return np.array([v[0] for v in rows]), np.array([v[1] for v in rows])


def _interval_norm_bounds(a: tuple[npt.NDArray[np.float64], ...]) -> tuple[float, ...]:
    """Return Euclidean norm bounds, including intervals spanning zero."""
    minimum = np.where(a[0] > 0.0, a[0], np.where(a[1] < 0.0, -a[1], 0.0))
    scale = float(np.max(minimum, initial=0.0))
    lower = scale
    if scale > 0.0:
        total = 0.0
        for value in minimum.ravel():
            ratio = max(0.0, math.nextafter(float(value) / scale, -math.inf))
            square = max(0.0, math.nextafter(ratio * ratio, -math.inf))
            total = max(0.0, math.nextafter(total + square, -math.inf))
        root = max(0.0, math.nextafter(math.sqrt(total), -math.inf))
        lower = max(lower, math.nextafter(scale * root, -math.inf))
    return lower, _interval_norm_upper(a)


def _interval_unit_vector(
    a: tuple[npt.NDArray[np.float64], ...],
) -> tuple[npt.NDArray[np.float64], ...]:
    """Enclose normalization; reject a denominator that may be zero."""
    lower, upper = _interval_norm_bounds(a)
    if not lower > 0.0:
        raise ValueError("unresolved contact normal denominator")
    inverse = (math.nextafter(1.0 / upper, -math.inf), math.nextafter(1.0 / lower, math.inf))
    return _interval_multiply(a, inverse)


def _coercivity(H: tuple[npt.NDArray[np.float64], ...]) -> float | None:
    """Certify a tiny symmetric inverse bound; None: indefinite chart."""
    if len(H[0]) == 0:
        return math.inf
    if not np.all(np.isfinite(H)):
        raise ValueError("nonfinite closest-parameter Hessian enclosure")
    if len(H[0]) == 1:
        if H[0][0, 0] > 0.0:
            return float(H[0][0, 0])
        if H[1][0, 0] < 0.0:
            return None
    else:
        determinant = _interval_subtract(
            _interval_multiply(_interval_slice(H, (0, 0)), _interval_slice(H, (1, 1))),
            _interval_multiply(_interval_slice(H, (0, 1)), _interval_slice(H, (1, 0))),
        )
        if min(H[0][0, 0], H[0][1, 1]) > 0.0 and determinant[0] > 0.0:
            trace_upper = math.nextafter(float(H[1][0, 0] + H[1][1, 1]), math.inf)
            return max(0.0, math.nextafter(float(determinant[0]) / trace_upper, -math.inf))
        if min(H[1][0, 0], H[1][1, 1]) < 0.0 or determinant[1] < 0.0:
            return None
    raise ValueError("loaded friction has a nonregular closest-parameter tangent")


def strict_interior_chart(
    weights: npt.NDArray[np.float64] | Sequence[float], xi: tuple[float, ...] | None
) -> bool:
    """Only a strict TRI/Q1 face interior has one full surface chart."""
    m = len(weights)
    if m not in (3, 4) or any(not math.isfinite(float(w)) or float(w) <= 0.0 for w in weights):
        return False
    if m == 3:
        return True
    if xi is None:
        xi = (
            weights[1] + weights[2] - weights[0] - weights[3],
            weights[2] + weights[3] - weights[0] - weights[1],
        )
    return len(xi) == 2 and all(math.isfinite(float(v)) and abs(float(v)) < 1.0 for v in xi)


def _cross_matrix_interval(
    v: tuple[npt.NDArray[np.float64], ...],
) -> tuple[npt.NDArray[np.float64], ...]:
    rows = (
        (0.0, _interval_negate(_interval_slice(v, 2)), _interval_slice(v, 1)),
        (_interval_slice(v, 2), 0.0, _interval_negate(_interval_slice(v, 0))),
        (_interval_negate(_interval_slice(v, 1)), _interval_slice(v, 0), 0.0),
    )
    lower = np.zeros((3, 3))
    upper = np.zeros((3, 3))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            if isinstance(value, tuple):
                lower[i, j], upper[i, j] = value
    return lower, upper


def regular_interior_geometry(
    prepared: "tuple[_ChartData, int]",
    outward_normal: npt.ArrayLike,
) -> tuple[npt.NDArray[np.float64], float] | None:
    """Use the surface normal and its signed depth on a certified interior.

    The closest residual is parallel to this normal in the exact smooth
    nearest-point problem. Evaluating the equivalent surface expression
    avoids normalizing roundoff in a vanishing residual. Boundary/weak
    charts return None and keep their genuine distance-dependent angular
    sensitivity.
    """
    data, exponent = prepared
    surface = data[3] if len(data) > 3 else None
    if surface is None:
        return None
    outward = np.asarray(outward_normal, dtype=float)
    if outward.shape != (3,) or not np.all(np.isfinite(outward)):
        raise ValueError("invalid strict-interior outward normal")
    orientation = _interval_dot(surface["normal"], _interval_point(outward))
    if orientation[0] > 0.0:
        sign = 1.0
    elif orientation[1] < 0.0:
        sign = -1.0
    else:
        raise ValueError("unresolved strict-interior surface orientation")
    T = _interval_midpoint(data[2][0][0])
    area = np.cross(T[:, 0], T[:, 1])
    length = math.hypot(*area)
    if not math.isfinite(length) or not length > 0.0:
        raise ValueError("nonregular strict-interior surface normal")
    normal = sign * area / length
    relative = _interval_midpoint(data[0])
    depth = -((normal[0] * relative[0] + normal[1] * relative[1]) + normal[2] * relative[2])
    try:
        depth = math.ldexp(float(depth), int(exponent))
    except OverflowError:
        raise ValueError("nonfinite strict-interior normal depth") from None
    if not math.isfinite(depth):
        raise ValueError("nonfinite strict-interior normal depth")
    return normal, depth  # type: ignore[return-value]


def _chart_data(
    points: npt.NDArray[np.float64],
    slave: npt.NDArray[np.float64],
    weights: npt.NDArray[np.float64],
    xi: tuple[float, ...] | None,
) -> "_ChartData":
    """Build all regular charts, with weakly active entering directions."""
    m = len(points)
    # One outward ulp encloses each scaled coordinate subtraction. Preserve
    # exact zero components, including a planar face's constant coordinate.
    X, S = _coordinate_intervals(points), _coordinate_intervals(slave)
    Q = _interval_matmul(_interval_point(weights.reshape(1, m)), X)
    r = _interval_subtract(S, _interval_slice(Q, 0))
    charts = []
    interior = strict_interior_chart(weights, xi)
    curvature = _interval_point(np.zeros(3))

    def append(
        D: tuple[npt.NDArray[np.float64], ...],
        curvature: tuple[npt.NDArray[np.float64], ...] | None = None,
        required: bool = False,
    ) -> None:
        T = _interval_matmul(_interval_transpose(X), D)
        H = _interval_matmul(_interval_transpose(T), T)
        if curvature is not None:
            q = _interval_dot(r, curvature)
            H = _interval_subtract(
                H, _interval_multiply(q, _interval_point(np.array(((0.0, 1.0), (1.0, 0.0)))))
            )
        lower = _coercivity(H)
        if lower is None:
            if required:
                raise ValueError("selected closest chart is not a minimum")
            return
        if not lower > 0.0:
            raise ValueError("loaded friction has a nonregular closest-parameter tangent")
        charts.append((T, D, H, lower))

    if m == 4:
        if xi is None:
            xi = (
                weights[1] + weights[2] - weights[0] - weights[3],
                weights[2] + weights[3] - weights[0] - weights[1],
            )
        u, v = xi
        lo_u, hi_u = (
            _interval_subtract(_interval_point(1.0), _interval_point(u)),
            _interval_add(_interval_point(1.0), _interval_point(u)),
        )
        lo_v, hi_v = (
            _interval_subtract(_interval_point(1.0), _interval_point(v)),
            _interval_add(_interval_point(1.0), _interval_point(v)),
        )
        rows = (
            (_interval_negate(lo_v), _interval_negate(lo_u)),
            (lo_v, _interval_negate(hi_u)),
            (hi_v, hi_u),
            (_interval_negate(hi_v), lo_u),
        )
        D: tuple[npt.NDArray[np.float64], ...] | npt.NDArray[np.float64] = tuple(
            0.25 * np.array([[row[k][side] for k in range(2)] for row in rows]) for side in (0, 1)
        )
        T = _interval_matmul(_interval_transpose(X), D)  # type: ignore[arg-type]
        gradient = _interval_negate(
            _interval_matmul(_interval_transpose(T), (r[0][:, None], r[1][:, None]))
        )
        required, weak = [], []
        for k, value in enumerate(xi):
            if abs(value) < 1.0:
                required.append(k)
            elif not (
                (value <= -1.0 and gradient[0][k, 0] > 0.0)
                or (value >= 1.0 and gradient[1][k, 0] < 0.0)
            ):
                weak.append(k)
        curvature = _interval_slice(
            _interval_matmul(_interval_point(np.array(((0.25, -0.25, 0.25, -0.25),))), X), 0
        )
        for mask in range(1 << len(weak)):
            free = sorted(required + [k for j, k in enumerate(weak) if mask & (1 << j)])
            must_minimize = not mask or (len(required) == 1 and len(free) == 2)
            append(
                (D[0][:, free], D[1][:, free]),
                curvature if len(free) == 2 else None,
                required=must_minimize,
            )
    elif m == 3:
        active = [j for j, w in enumerate(weights) if w > 0.0]
        full = _interval_point(np.array(((-1.0, -1.0), (1.0, 0.0), (0.0, 1.0))))
        if len(active) == 3:
            append(full, required=True)
        elif len(active) == 2:
            D = np.zeros((m, 1))
            D[active[0], 0], D[active[1], 0] = -1.0, 1.0
            append(_interval_point(D), required=True)
            inward = -weights.copy()
            inward[next(j for j in range(m) if j not in active)] += 1.0
            tangent = _interval_slice(_interval_matmul(_interval_point(inward[None, :]), X), 0)
            if _interval_negate(_interval_dot(tangent, r))[0] <= 0.0:
                append(full)
        else:
            append(_interval_point(np.empty((m, 0))), required=True)
            weak_edges = 0
            for j in range(m):
                if j == active[0]:
                    continue
                D = np.zeros((m, 1))
                D[active[0], 0], D[j, 0] = -1.0, 1.0
                T = _interval_slice(
                    _interval_matmul(_interval_transpose(X), _interval_point(D)), (slice(None), 0)
                )
                if _interval_negate(_interval_dot(T, r))[0] <= 0.0:
                    append(_interval_point(D))
                    weak_edges += 1
            if weak_edges == 2:
                append(full)
    else:
        active = [j for j, w in enumerate(weights) if w > 0.0]
        if len(active) > 2 or not active:
            raise ValueError("unsupported closest-chart derivative")
        if len(active) == 2:
            D = np.zeros((m, 1))
            D[active[0], 0], D[active[1], 0] = -1.0, 1.0
            append(_interval_point(D), required=True)
        else:
            append(_interval_point(np.empty((m, 0))), required=True)
            i = active[0]
            for j in ((i - 1) % m, (i + 1) % m):
                D = np.zeros((m, 1))
                D[i, 0], D[j, 0] = -1.0, 1.0
                T = _interval_slice(
                    _interval_matmul(_interval_transpose(X), _interval_point(D)), (slice(None), 0)
                )
                if _interval_negate(_interval_dot(T, r))[0] <= 0.0:
                    append(_interval_point(D))
    surface = None
    if interior:
        T = charts[0][0]
        area = _interval_cross(
            _interval_slice(T, (slice(None), 0)), _interval_slice(T, (slice(None), 1))
        )
        area_lower, _ = _interval_norm_bounds(area)
        if not area_lower > 0.0:
            raise ValueError("nonregular strict-interior surface area")
        surface = dict(
            normal=_interval_unit_vector(area), area_lower=area_lower, curvature=curvature
        )
    return r, np.r_[-weights, 1.0], charts, surface


def prepare_closest_chart(
    vertices: Sequence[int | np.int64],
    weights: npt.ArrayLike,
    coordinates: npt.ArrayLike,
    node: int,
    xieta: tuple[float, ...] | None,
) -> "tuple[_ChartData, int]":
    """Cheap preflight before per-node episode/transfer publication.

    The returned metadata is transient, for the current endpoint only. It
    contains no inverse and does not touch the loaded frame/spin caches.
    """
    nodes = [*(int(v) for v in vertices), int(node)]
    points, exponent = scaled_points(nodes, coordinates)
    return _chart_data(points[:-1], points[-1], np.asarray(weights), xieta), exponent


@dataclass(frozen=True, slots=True)
class _ChartNorms:
    point: npt.NDArray[np.float64]
    relative: npt.NDArray[np.float64]
    weights: npt.NDArray[np.float64]
    normal: npt.NDArray[np.float64]
    tangent_residual: float = 0.0
    tangent_derivative: npt.NDArray[np.float64] | None = None

    def __iter__(self) -> Iterator[npt.NDArray[np.float64]]:
        return iter((self.point, self.relative, self.weights, self.normal))

    def __getitem__(
        self, key: int | slice
    ) -> npt.NDArray[np.float64] | tuple[npt.NDArray[np.float64], ...]:
        return (self.point, self.relative, self.weights, self.normal)[key]


def _differentiate_chart(
    data: "_ChartData",
) -> "_ChartNorms":
    """Enclose implicit differential norms using a certified residual."""
    r, a, charts = data[:3]
    surface = data[3] if len(data) > 3 else None
    m = len(a) - 1
    if surface is None:
        low_abs = np.where(r[0] > 0.0, r[0], np.where(r[1] < 0.0, -r[1], 0.0))
        distance_lower = max(0.0, math.nextafter(math.hypot(*low_abs), -math.inf))
        distance_upper = _interval_norm_upper(r)
        if not distance_lower > 0.0:
            raise ValueError("loaded friction has unresolved zero closest distance")
        inverse_distance = (
            math.nextafter(1.0 / distance_upper, -math.inf),
            math.nextafter(1.0 / distance_lower, math.inf),
        )
        n = _interval_multiply(_interval_negate(r), inverse_distance)
    else:
        n = surface["normal"]
    P = _interval_subtract(
        _interval_point(np.eye(3)),
        _interval_multiply((n[0][:, None], n[1][:, None]), (n[0][None, :], n[1][None, :])),
    )
    R, W, N = np.zeros(m + 1), np.zeros((m, m + 1)), np.zeros(m + 1)
    e = 0.0
    Dt = None
    z_upper = factor = 0.0
    if surface is not None:
        T = charts[0][0]
        tnorm = _interval_norm_upper(T)
        determinant = max(
            0.0, math.nextafter(surface["area_lower"] * surface["area_lower"], -math.inf)
        )
        gram_lower = max(0.0, math.nextafter(determinant / mul(tnorm, tnorm), -math.inf))
        z_upper = div(
            _interval_norm_upper(
                _interval_matmul(_interval_transpose(T), (r[0][:, None], r[1][:, None]))
            ),
            gram_lower,
        )
        e = min(
            _interval_norm_upper(_interval_matmul(P, (r[0][:, None], r[1][:, None]))),
            mul(tnorm, z_upper),
        )
        factor = add(1.0, mul(2.0, div(mul(tnorm, tnorm), gram_lower)))
        Dt = np.zeros(m + 1)
    for T, D, H, lower in charts:
        tnorm = _interval_norm_upper(T)
        for k in range(m + 1):
            rhs = _interval_multiply(_interval_point(a[k]), _interval_transpose(T))
            if k < m:
                rhs = _interval_add(
                    rhs,
                    _interval_multiply(
                        (D[0][k, :, None], D[1][k, :, None]), (r[0][None, :], r[1][None, :])
                    ),
                )
            if len(H[0]):
                parameter = np.linalg.solve(_interval_midpoint(H), _interval_midpoint(rhs))
                residual = _interval_subtract(rhs, _interval_matmul(H, _interval_point(parameter)))
                error = div(_interval_norm_upper(residual), lower)
            else:
                parameter, error = np.empty((0, 3)), 0.0
            relative = _interval_subtract(
                _interval_point(a[k] * np.eye(3)), _interval_matmul(T, _interval_point(parameter))
            )
            extra = mul(tnorm, error)
            R[k] = max(R[k], add(_interval_norm_upper(relative), extra))
            if surface is None:
                normal_bound = div(
                    add(_interval_norm_upper(_interval_matmul(P, relative)), extra), distance_lower
                )
            else:
                # Dn = (I-nn^T) D(qu x qv)/area. The implicit parameter
                # solve error changes both tangents only through quv; no
                # vanishing closest-distance denominator enters this chart.
                c = surface["curvature"]
                cu = (c[0][:, None], c[1][:, None])
                du = _interval_matmul(cu, _interval_point(parameter[1:2]))
                dv = _interval_matmul(cu, _interval_point(parameter[0:1]))
                if k < m:
                    du = _interval_add(
                        du,
                        _interval_multiply(_interval_slice(D, (k, 0)), _interval_point(np.eye(3))),
                    )
                    dv = _interval_add(
                        dv,
                        _interval_multiply(_interval_slice(D, (k, 1)), _interval_point(np.eye(3))),
                    )
                u, v = _interval_slice(T, (slice(None), 0)), _interval_slice(T, (slice(None), 1))
                derivative = _interval_subtract(
                    _interval_matmul(_cross_matrix_interval(u), dv),
                    _interval_matmul(_cross_matrix_interval(v), du),
                )
                solve_error = mul(
                    add(_interval_norm_upper(u), _interval_norm_upper(v)),
                    mul(_interval_norm_upper(c), error),
                )
                normal_bound = div(
                    add(_interval_norm_upper(_interval_matmul(P, derivative)), solve_error),
                    surface["area_lower"],
                )
                dT = add(
                    add(_interval_norm_upper(du), _interval_norm_upper(dv)),
                    mul(2.0, mul(_interval_norm_upper(c), error)),
                )
                Dt[k] = max(Dt[k], mul(mul(factor, dT), z_upper))  # type: ignore[index]
            N[k] = max(N[k], normal_bound)
            for j in range(m):
                row = (D[0][j : j + 1], D[1][j : j + 1])
                W[j, k] = max(
                    W[j, k],
                    add(
                        _interval_norm_upper(_interval_matmul(row, _interval_point(parameter))),
                        mul(_interval_norm_upper(row), error),
                    ),
                )
    return _ChartNorms(_interval_midpoint(r), R, W, N, e, Dt)


def geometry_envelope(
    point: "PreparedContactPoint",
    law: "ContactLawPoint",
    coordinates: npt.ArrayLike,
    spin: tuple[tuple[int, ...], npt.NDArray[np.float64], npt.NDArray[np.float64]],
    frame_cache: dict[tuple[int, ...], dict[str, Any]],
    chart_cache: "Mapping[tuple[int, tuple[int, ...]], tuple[_ChartData, int]] | None" = None,
    normal_force: float | None = None,
    *,
    differential: "tuple[_ChartData, int, _ChartNorms] | None" = None,
) -> tuple[list[int], npt.NDArray[np.float64], npt.NDArray[np.float64] | None]:
    """Nonnegative block envelope of the *preload connection* derivative.

    The closest-point chart and material-frame connection supply the
    derivative bounds on the active force stencil.
    """
    nodes = [int(v) for v in point.vertices] + [int(point.node)]
    force_scale = max(abs(float(v)) for v in law.friction)
    if force_scale == 0.0:
        return nodes, np.zeros((len(nodes), len(nodes))), None
    anchors = tuple(int(v) for v in spin[0])
    cache = frame_cache.get(anchors)
    if cache is None:
        cache = frame_cache.setdefault(anchors, frame_envelope(anchors, coordinates))
    exponent = cache["exponent"]
    origin = np.asarray(coordinates)[anchors[0]]
    delta = np.asarray(coordinates)[nodes] - origin
    points = np.ldexp(delta, -exponent)
    if not np.all(np.isfinite(points)) or np.any((delta != 0.0) & (points == 0.0)):
        raise ValueError("unresolved normalized contact geometry")
    weights = np.asarray(point.weights)
    prepared = (
        None if chart_cache is None else chart_cache.get((int(point.node), tuple(nodes[:-1])))
    )
    if differential is not None:
        data, chart_exponent, norms = differential
        r, rn, W, normal_norm = norms
        r = np.ldexp(r, chart_exponent - exponent)
        W = np.array(
            [[power_product(float(v), 1.0, exponent - chart_exponent) for v in row] for row in W]
        )
        normal_norm = np.array(
            [power_product(float(v), 1.0, exponent - chart_exponent) for v in normal_norm]
        )
    elif prepared is None:
        data = _chart_data(points[:-1], points[-1], weights, point.xieta)
        chart_exponent = exponent
        r, rn, W, normal_norm = _differentiate_chart(data)
    else:
        data, chart_exponent = prepared
        r, rn, W, normal_norm = _differentiate_chart(data)
        r = np.ldexp(r, chart_exponent - exponent)
        W = np.array(
            [[power_product(float(v), 1.0, exponent - chart_exponent) for v in row] for row in W]
        )
        normal_norm = np.array(
            [power_product(float(v), 1.0, exponent - chart_exponent) for v in normal_norm]
        )
    distance = power_product(_interval_norm_upper(data[0]), 1.0, chart_exponent - exponent)
    if not distance > 0.0:
        raise ValueError("loaded friction has zero closest distance")
    order = [anchors.index(int(v)) for v in point.vertices]
    bn = np.r_[cache["norm"][order], 0.0]
    beta = np.zeros((len(nodes), len(nodes)))
    beta[:-1, :-1] = cache["beta"][np.ix_(order, order)]
    a = np.r_[-weights, 1.0]
    h = np.array([add(abs(float(ai)), mul(distance, float(bi))) for ai, bi in zip(a, bn)])
    on = np.array([add(float(v), float(b)) for v, b in zip(normal_norm, bn)])
    W = np.vstack((W, np.zeros((1, len(nodes)))))
    unit_force = np.asarray(law.friction) / force_scale
    unit_upper = np.where(
        np.asarray(law.friction) == 0.0, 0.0, np.nextafter(np.abs(unit_force), math.inf)
    )
    F = _norm_upper(unit_upper)
    moment = mul(distance, F)
    G = np.empty((len(nodes), len(nodes)))
    for i in range(len(nodes)):
        for k in range(len(nodes)):
            value = mul(F, add(W[i, k], add(mul(bn[i], rn[k]), mul(h[i], on[k]))))
            value = add(value, mul(moment, beta[i, k]))
            G[i, k] = power_product(value, force_scale, -exponent)
    # Optional alternative to the isotropic normal Schur majorant. Reuse
    # this same closest-chart differential; an unrepresentable absolute
    # normal connection only discards the alternative, not the robust
    # bound.
    normal_connection = None
    if normal_force is not None:
        try:
            normal_connection = np.array(
                [
                    [
                        power_product(
                            add(float(W[i, k]), mul(abs(float(a[i])), float(normal_norm[k]))),
                            normal_force,
                            -exponent,
                        )
                        for k in range(len(nodes))
                    ]
                    for i in range(len(nodes))
                ]
            )
        except ValueError:
            normal_connection = None
    return nodes, G, normal_connection


def _mass_term(value: float, mass: float, m0: float) -> float:
    if value == 0.0 or mass == 0.0:
        return 0.0
    mv, ev = math.frexp(float(value))
    mm, em = math.frexp(m0)
    mi, ei = math.frexp(mass)
    return power_product(mul(mv, mv), div(mm, mi), 2 * ev + em - ei)


def _root_mass_ratio(m0: float, mass: float) -> float:
    if mass == 0.0:
        return 0.0
    a, ea = math.frexp(m0)
    b, eb = math.frexp(mass)
    power, odd = divmod(ea - eb, 2)
    return math.nextafter(math.ldexp(math.sqrt((a / b) * (2.0 if odd else 1.0)), power), math.inf)


def _comparison_rate(symmetric: npt.NDArray[np.float64], root: Sequence[float]) -> float:
    """Bound the rate of a nonnegative block comparison, in m0 units."""
    scaled = np.empty_like(symmetric)
    row_max = 0.0
    for i in range(len(root)):
        row = 0.0
        for j in range(len(root)):
            scaled[i, j] = mul(mul(float(symmetric[i, j]), root[i]), root[j])
            row = add(row, float(scaled[i, j]))
        row_max = max(row_max, row)
    return min(row_max, _norm_upper(scaled))


def _normal_rotation_difference(
    axis: tuple[npt.NDArray[np.float64], ...], cosine: tuple[npt.NDArray[np.float64], ...]
) -> float:
    """Outward Frobenius norm of the literal Rodrigues matrix minus I."""
    k = _interval_unit_vector(axis)
    skew = _interval_point(np.zeros((3, 3)))
    for i, j, a, sign in (
        (0, 1, 2, -1.0),
        (0, 2, 1, 1.0),
        (1, 0, 2, 1.0),
        (1, 2, 0, -1.0),
        (2, 0, 1, -1.0),
        (2, 1, 0, 1.0),
    ):
        value = _interval_multiply(_interval_point(sign), _interval_slice(axis, a))
        skew[0][i, j], skew[1][i, j] = value
    outer = _interval_multiply((k[0][:, None], k[1][:, None]), (k[0][None, :], k[1][None, :]))
    difference = _interval_add(
        _interval_multiply(
            _interval_subtract(cosine, _interval_point(1.0)), _interval_point(np.eye(3))
        ),
        skew,
    )
    return _interval_norm_upper(
        _interval_add(
            difference, _interval_multiply(_interval_subtract(_interval_point(1.0), cosine), outer)
        )
    )


def _normal_transport_rotation(
    previous: npt.NDArray[np.float64],
    normal: npt.NDArray[np.float64],
    lower: float,
    upper: float,
    cosine: tuple[float | npt.NDArray[np.float64], ...],
) -> bool:
    """Certify the existing law's smooth branch at represented normals.

    The usual outward comparison suffices away from its two cuts. Only an
    inconclusive enclosure uses exact dyadics; exact cut points and
    disagreement with the literal floating law still refuse. This does not
    regularize a cut or prove stability for an interval that crosses it.
    """
    if upper < 1e-12 or float(cosine[1]) < -0.999999:
        return False
    if lower > 1e-12 and float(cosine[0]) > -0.999999:
        return True
    from fractions import Fraction

    a, b = ([Fraction(float(v)) for v in vector] for vector in (previous, normal))
    axis = [a[j] * b[k] - a[k] * b[j] for j, k in ((1, 2), (2, 0), (0, 1))]
    squared = sum(value * value for value in axis)
    exact_cosine = sum(x * y for x, y in zip(a, b))
    threshold = Fraction(1e-12) ** 2
    cut = Fraction(-0.999999)
    if squared < threshold or exact_cosine < cut:
        rotation = False
    elif squared > threshold and exact_cosine > cut and lower > 0.0:
        rotation = True
    else:
        raise ValueError(
            "finite friction transport crosses an unresolved branch cut "
            f"[{CONTACT_FRICTION_TRANSPORT_UNRESOLVED}]"
        )
    # Match state.slip_transport/normal_averaged_drive's fresh operands,
    # not a different reduction or an unrounded real-arithmetic branch
    # alone.
    n0, n = np.array(previous, dtype=float), np.array(normal, dtype=float)
    literal = not (
        float(np.linalg.norm(np.cross(n0, n))) < 1e-12 or float(np.dot(n0, n)) < -0.999999
    )
    if literal != rotation:
        raise ValueError(
            "finite friction transport crosses an unresolved branch cut "
            f"[{CONTACT_FRICTION_TRANSPORT_UNRESOLVED}]"
        )
    return rotation


def _finite_history_error(
    point: "PreparedContactPoint",
    coordinates: npt.NDArray[np.float64],
    increment: npt.NDArray[np.float64] | None,
    spin: tuple[tuple[int, ...], npt.NDArray[np.float64], npt.NDArray[np.float64]],
    history_spin: tuple[tuple[int, ...], npt.NDArray[np.float64], npt.NDArray[np.float64]] | None,
    chart_cache: "Mapping[tuple[int, tuple[int, ...]], tuple[_ChartData, int]] | None",
    chart_differential_cache: Mapping[tuple[int, tuple[int, ...]], _ChartNorms] | None = None,
    previous_coordinates: npt.NDArray[np.float64] | None = None,
) -> "tuple[dict[int, float], tuple[_ChartData, int, _ChartNorms] | None]":
    """Return the outward input-block difference of a finite spring update.

    The old endpoint and history are fixed. This augments, rather than
    replaces, the instantaneous force-map and preload comparison. At onset
    the increment fraction is in [0,1]: retaining the full-interval error
    conservatively bounds its geometric derivative. Its fraction derivative
    is covered separately by the onset normal-load coupling.
    """
    context: FrictionIncrementData = point.history  # type: ignore[assignment]
    if (increment is None and previous_coordinates is None) or context.previous_frame is None:
        raise ValueError("finite friction bound needs completed-interval kinematics")
    if not math.isfinite(point.onset_tau) or not 0.0 <= point.onset_tau <= 1.0:
        raise ValueError("finite friction bound requires a fraction in [0,1]")
    if point.new and context.old_weights is not None:
        raise ValueError("fresh friction bound requires the current-only drive")
    vertices = tuple(int(v) for v in point.vertices)
    anchors, current = point.material_basis()
    previous = context.previous_frame
    origin = int(anchors[0])
    d, s, n = np.asarray(point.displacement), np.asarray(point.slip0), np.asarray(point.normal)
    D, S, nn = _norm_upper(d), _norm_upper(s), _norm_upper(n)
    averaged = context.old_weights is not None
    current_drive = d if not averaged else np.asarray(context.current_displacement)
    if averaged and (
        current_drive.shape != (3,) or np.shape(context.old_weights) != (len(vertices),)  # type: ignore[arg-type]
    ):
        raise ValueError("same-facet friction bound lost its accepted drive authority")
    Db = _norm_upper(current_drive)
    old_difference = _interval_multiply(_interval_point(-1.0), _interval_point(current_drive))
    coefficient_difference: dict[int, tuple[npt.NDArray[np.float64], ...]] = {}
    ell = []
    for j, node in enumerate(vertices):
        if previous_coordinates is not None:
            now = _interval_subtract(
                _interval_point(coordinates[node]), _interval_point(coordinates[origin])
            )
            old = _interval_subtract(
                _interval_point(previous_coordinates[node]),
                _interval_point(previous_coordinates[origin]),
            )
            if np.array_equal(previous, current):
                rotated = old
            else:
                rotated = _interval_point(np.zeros(3))
                for a, b in zip(previous, current):
                    rotated = _interval_add(
                        rotated,
                        _interval_multiply(
                            _interval_dot(_interval_point(a), old), _interval_point(b)
                        ),
                    )
            fixed = np.array_equal(
                coordinates[node], previous_coordinates[node]
            ) and np.array_equal(coordinates[origin], previous_coordinates[origin])
            value = (
                0.0
                if fixed and np.array_equal(previous, current)
                else _interval_norm_upper(_interval_subtract(now, rotated))
            )
        else:
            delta = _interval_subtract(
                _interval_point(increment[node]),  # type: ignore[index]
                _interval_point(increment[origin]),  # type: ignore[index]
            )
            if np.array_equal(previous, current):
                value = (
                    0.0
                    if np.array_equal(increment[node], increment[origin])  # type: ignore[index]
                    else _interval_norm_upper(delta)
                )
            else:
                now = _interval_subtract(
                    _interval_point(coordinates[node]), _interval_point(coordinates[origin])
                )
                old = _interval_subtract(now, delta)
                rotated = _interval_point(np.zeros(3))
                for a, b in zip(previous, current):
                    rotated = _interval_add(
                        rotated,
                        _interval_multiply(
                            _interval_dot(_interval_point(a), old), _interval_point(b)
                        ),
                    )
                value = _interval_norm_upper(_interval_subtract(now, rotated))
        ell.append(value)
        if averaged:
            if previous_coordinates is None and np.array_equal(previous, current):
                now = _interval_subtract(
                    _interval_point(coordinates[node]), _interval_point(coordinates[origin])
                )
                rotated = _interval_subtract(now, delta)
            dw = _interval_subtract(
                _interval_point(float(point.weights[j])),
                _interval_point(float(context.old_weights[j])),  # type: ignore[index]
            )
            old_difference = _interval_add(old_difference, _interval_multiply(dw, rotated))
            coefficient_difference[node] = _interval_add(
                coefficient_difference.get(node, _interval_point(0.0)), dw
            )
            coefficient_difference[origin] = _interval_subtract(
                coefficient_difference.get(origin, _interval_point(0.0)), dw
            )
    if (
        D == 0.0
        and S == 0.0
        and not any(ell)
        and (not averaged or np.array_equal(context.old_weights, point.weights))  # type: ignore[arg-type]
    ):
        if not averaged or point.normal0 is None:
            return {}, None
        axis = _interval_cross(_interval_point(np.asarray(point.normal0)), _interval_point(n))
        _, thi = _interval_norm_bounds(axis)
        cosine = _interval_dot(_interval_point(np.asarray(point.normal0)), _interval_point(n))
        if thi < 1e-12 or float(cosine[1]) < -0.999999:
            return {}, None  # C=0 on the certified projection branch
    V = _interval_norm_upper(old_difference) if averaged else 0.0
    prepared = None if chart_cache is None else chart_cache.get((int(point.node), vertices))
    if prepared is None:
        prepared = prepare_closest_chart(
            vertices, point.weights, coordinates, point.node, point.xieta
        )
    data, exponent = prepared
    norms = (
        None
        if chart_differential_cache is None
        else chart_differential_cache.get((int(point.node), vertices))
    )
    if norms is None:
        norms = _differentiate_chart(data)
    _, _, weights, normal = norms
    ids = [*vertices, int(point.node)]
    W = [[power_product(float(v), 1.0, -exponent) for v in row] for row in weights]
    N = {node: power_product(float(v), 1.0, -exponent) for node, v in zip(ids, normal)}
    Bc = dict(zip(map(int, spin[0]), map(float, spin[2])))
    if S and context.anchors is not None:
        if history_spin is None or tuple(map(int, history_spin[0])) != tuple(
            map(int, context.anchors)
        ):
            raise ValueError("finite friction bound lost original history anchors")
        Bh = dict(zip(map(int, history_spin[0]), map(float, history_spin[2])))
    else:
        Bh = Bc if S else {}
    unit = _interval_subtract(
        _interval_point(1.0), _interval_dot(_interval_point(n), _interval_point(n))
    )
    projection = max(1.0, abs(float(unit[0])), abs(float(unit[1])))
    previous_normal = point.normal0
    branch, n0norm, M, factor, turn_norm = "projection", 0.0, 0.0, 0.0, 0.0
    if (S or averaged) and previous_normal is not None:
        n0 = np.asarray(previous_normal)
        n0norm = _norm_upper(n0)
        axis = _interval_cross(_interval_point(n0), _interval_point(n))
        tlo, thi = _interval_norm_bounds(axis)
        cosine = _interval_dot(_interval_point(n0), _interval_point(n))
        if _normal_transport_rotation(n0, n, tlo, thi, cosine):
            branch = "rotation"
            one = _interval_subtract(_interval_point(1.0), cosine)
            turn = max(abs(float(one[0])), abs(float(one[1])))
            M = add(add(max(abs(float(cosine[0])), abs(float(cosine[1]))), thi), turn)
            factor = add(4.0, div(mul(2.0, turn), tlo))
            if averaged:
                turn_norm = _normal_rotation_difference(axis, cosine)
    order = list(dict.fromkeys([*ids, *Bh, *N]))
    direct, radius = {}, 0.0
    if averaged and branch == "rotation":
        direct = {int(point.node): 1.0}
        for node, w in zip(vertices, point.weights):
            direct[node] = add(direct.get(node, 0.0), abs(float(w)))
        radius = _norm_upper(
            material_residual(
                np.asarray(coordinates)[list(point.vertices)],  # type: ignore[index]
                point.weights,
                point.position,
            )
        )
    error = {}
    for node in order:
        normal_k, bc, bh = N.get(node, 0.0), Bc.get(node, 0.0), Bh.get(node, 0.0)
        transport = 0.0
        if S:
            sk = mul(S, bh)
            if branch == "projection":
                transport = add(mul(projection, sk), mul(mul(mul(2.0, nn), S), normal_k))
            else:
                ak = add(mul(nn, mul(n0norm, bh)), mul(n0norm, normal_k))
                transport = add(
                    mul(projection, add(mul(M, sk), mul(mul(S, ak), factor))),
                    mul(mul(mul(mul(2.0, nn), M), S), normal_k),
                )
        weight = 0.0
        if node in ids:
            k = ids.index(node)
            for j, value in enumerate(ell):
                weight = add(weight, mul(value, W[j][k]))
        if averaged:
            delta = coefficient_difference.get(node, _interval_point(0.0))
            coefficient = max(abs(float(delta[0])), abs(float(delta[1])))
            old_error = add(coefficient, mul(V, bc))
            current_error = add(mul(Db, bc), weight)
            drive_error = mul(0.5, add(old_error, current_error))
            value = add(transport, mul(projection, drive_error))
            if branch == "rotation":
                h = add(direct.get(node, 0.0), mul(radius, bc))
                jd = add(h, drive_error)
                ak = add(mul(nn, mul(n0norm, bc)), mul(n0norm, normal_k))
                dc = add(
                    mul(mul(mul(2.0, nn), normal_k), turn_norm), mul(projection, mul(ak, factor))
                )
                turn_error = mul(0.5, add(mul(mul(projection, turn_norm), jd), mul(dc, D)))
                value = add(value, turn_error)
        else:
            value = add(transport, mul(projection, add(mul(D, bc), weight)))
        value = add(value, mul(mul(mul(2.0, nn), D), normal_k))
        error[node] = value
    return error, (data, exponent, norms)


def _damping_position_matrix(
    point: "PreparedContactPoint",
    law: "ContactLawPoint",
    velocity: npt.ArrayLike | None,
    nodes: Sequence[int],
    g: Mapping[int, float],
    correction: Mapping[int, float],
    damping: float,
    mu: float,
    coupled: bool,
    spring_only: bool,
    differential: "tuple[_ChartData, int, _ChartNorms]",
) -> npt.NDArray[np.float64]:
    """Fixed-velocity position derivative of the actual normal damper/load.

    W and N come from the closest-point normal chart. This is a nonnegative
    input/output block norm comparison; it does not change the
    frozen-position velocity bound.
    """
    if velocity is None:
        raise ValueError("damped contact position bound requires nodal velocities")
    velocity = np.asarray(velocity)
    vertices = tuple(int(v) for v in point.vertices)
    ids = (*vertices, int(point.node))
    _, exponent, (_, _, weights, normal) = differential
    n = _norm_upper(point.normal)
    relative = _norm_upper(point.velocity)
    speed = []
    for vertex in vertices:
        speed.append(
            0.0
            if np.array_equal(velocity[vertex], velocity[vertices[0]])
            else _interval_norm_upper(
                _interval_subtract(
                    _interval_point(velocity[vertex]), _interval_point(velocity[vertices[0]])
                )
            )
        )
    N: dict[int, float]
    gamma: dict[int, float]
    W: dict[tuple[int, int], float]
    N, gamma, W = {}, {}, {}
    for k, node in enumerate(ids):
        nk = power_product(float(normal[k]), 1.0, -exponent)
        N[node] = add(N.get(node, 0.0), nk)
        weighted = 0.0
        for j, vertex in enumerate(vertices):
            wjk = power_product(float(weights[j][k]), 1.0, -exponent)
            W[vertex, node] = add(W.get((vertex, node), 0.0), wjk)
            weighted = add(weighted, mul(speed[j], wjk))
        value = mul(damping, add(mul(n, weighted), mul(relative, nk)))
        gamma[node] = add(gamma.get(node, 0.0), value)
    load_mu = mu if coupled and not spring_only else 0.0
    sigma = math.nextafter(math.hypot(n, load_mu), math.inf) if load_mu else n
    output = {node: add(mul(sigma, g[node]), mul(load_mu, correction[node])) for node in nodes}
    raw = np.zeros((len(nodes), len(nodes)))
    for i, ni in enumerate(nodes):
        for k, nk in enumerate(nodes):
            geometry = mul(
                float(law.normal_damping_force),
                add(mul(n, W.get((ni, nk), 0.0)), mul(g[ni], N.get(nk, 0.0))),
            )
            raw[i, k] = add(geometry, mul(output[ni], gamma.get(nk, 0.0)))
    return np.array(
        [
            [add(mul(0.5, float(raw[i, k])), mul(0.5, float(raw[k, i]))) for k in range(len(nodes))]
            for i in range(len(nodes))
        ]
    )


def _onset_fraction_coupling(point: "PreparedContactPoint", kt: float) -> float:
    """Bound Kt*|P d|*g_previous/(g_previous+p_raw)^2 at a fresh crossing.

    The previous positive observation is fixed. Differentiate the fraction
    from its original gaps, not 1-rounded_tau or a Coulomb-radius estimate.
    Exact binary64 scalar inputs avoid overflow and cancellation at tiny p.
    """
    if not point.new or point.onset_tau <= 0.0 or kt == 0.0:
        return 0.0
    if not math.isfinite(point.onset_tau) or point.onset_tau >= 1.0:
        raise ValueError("friction onset fraction cannot resolve a positive contact interval")
    from fractions import Fraction

    observation = point.observation
    before = float(getattr(observation, "signed_gap", math.nan))
    after = float(point.raw_penetration)
    if not (
        math.isfinite(before)
        and before > 0.0
        and math.isfinite(after)
        and after > 0.0
        and math.isfinite(kt)
        and kt >= 0.0
    ):
        raise ValueError("friction onset derivative needs its original positive gap observation")
    from imppy.contact.state import onset_tau

    if onset_tau(before, after)[0] != point.onset_tau:
        raise ValueError("friction onset derivative has inconsistent gap and fraction evidence")
    normal = _interval_point(np.asarray(point.normal))
    drive = _interval_point(np.asarray(point.displacement))
    tangent = _interval_subtract(drive, _interval_multiply(_interval_dot(normal, drive), normal))
    numerator = Fraction(kt) * Fraction(_interval_norm_upper(tangent)) * Fraction(before)
    denominator = (Fraction(before) + Fraction(after)) ** 2
    exact = numerator / denominator
    try:
        result = float(exact)
    except OverflowError:
        raise ValueError("nonfinite contact onset derivative bound") from None
    if not math.isfinite(result):
        raise ValueError("nonfinite contact onset derivative bound")
    return math.nextafter(result, math.inf) if Fraction(result) < exact else result


def _interior_residual_matrix(
    vertices: Sequence[int],
    node: int,
    nodes: Sequence[int],
    g: Mapping[int, float],
    h: Mapping[int, float],
    kn: float,
    mu_kn: float,
    differential: "tuple[_ChartData, int, _ChartNorms]",
) -> npt.NDArray[np.float64] | None:
    """Return the residual-only Schur comparison correction (actual force).

    Under the existing implicit closest-chart jet ds=0, t=T(T^T T)^-1 s.
    For arbitrary fixed episode offset/cap, 0<=N(p)/p,N'(p)<=Kn gives the
    added Kn*(W e+g Dt+g eN), plus coupled mu*Kn*h eN. Neither 1/p nor a
    zero-distance floor is evaluated. Floating CP iteration is not
    differentiated.
    """
    data, _, norms = differential
    if len(data) < 4 or data[3] is None:
        return None
    ids = (*vertices, int(node))
    N: dict[int, float] = {}
    Dt: dict[int, float] = {}
    W: dict[tuple[int, int], float] = {}
    e = norms.tangent_residual
    for k, nk in enumerate(ids):
        N[nk] = add(N.get(nk, 0.0), float(norms.normal[k]))
        Dt[nk] = add(Dt.get(nk, 0.0), float(norms.tangent_derivative[k]))  # type: ignore[index]
        for j, ni in enumerate(vertices):
            W[ni, nk] = add(W.get((ni, nk), 0.0), float(norms.weights[j, k]))
    raw = np.empty((len(nodes), len(nodes)))
    for i, ni in enumerate(nodes):
        for k, nk in enumerate(nodes):
            eN = mul(e, N.get(nk, 0.0))
            value = mul(kn, add(mul(e, W.get((ni, nk), 0.0)), mul(g[ni], add(Dt.get(nk, 0.0), eN))))
            if mu_kn:
                value = add(value, mul(mul(mu_kn, h[ni]), eN))
            raw[i, k] = value
    return np.array(
        [
            [add(mul(0.5, float(raw[i, k])), mul(0.5, float(raw[k, i]))) for k in range(len(nodes))]
            for i in range(len(nodes))
        ]
    )


def complete_dual_bounds(
    point: "PreparedContactPoint",
    law: "ContactLawPoint",
    coordinates: npt.NDArray[np.float64],
    spin: tuple[tuple[int, ...], npt.NDArray[np.float64], npt.NDArray[np.float64]] | None,
    mass: npt.NDArray[np.float64],
    kn: float,
    kt: float,
    damping: float,
    mu: float,
    coupled: bool,
    spring_only: bool,
    frame_cache: dict[tuple[int, ...], dict[str, Any]],
    chart_cache: "Mapping[tuple[int, tuple[int, ...]], tuple[_ChartData, int]] | None" = None,
    *,
    increment: npt.NDArray[np.float64] | None = None,
    history_spin: tuple[tuple[int, ...], npt.NDArray[np.float64], npt.NDArray[np.float64]]
    | None = None,
    velocity: npt.NDArray[np.float64] | None = None,
    chart_differential_cache: Mapping[tuple[int, tuple[int, ...]], _ChartNorms] | None = None,
    previous_coordinates: npt.NDArray[np.float64] | None = None,
) -> tuple[list[int], list[float], list[float], float]:
    """Comparison rows and pair ceiling including the loaded connection.

    Normal spring uses its Schur upper bound, not its absolute Hessian. The
    friction material derivative is bounded by Kt H^T H and its normal-load
    coupling; preload geometry is differentiated analytically. The damping
    coefficient retains its frozen-position velocity comparison. Positive
    damping additionally differentiates position at fixed nodal velocities;
    neither comparison is a general nonlinear/indefinite or nonsymmetric
    integration theorem.
    With point.history the completed finite-increment input comparison is
    added after the instantaneous choices. None retains this helper's
    instantaneous reference scope; production friction pairs require it,
    including fresh crossings whose fraction does not freeze their frame.
    The onset coefficient Kt |P d| g_previous/(g_previous+p_raw)^2 is added
    after the nodal and pair majorant choices. Its original positive gap
    observation and raw overlap must reproduce point.onset_tau unchanged.
    A fraction rounded to one is refused, as is an onset with positive
    friction and damping when the Coulomb limit includes the damper load.
    """
    vertices = [int(v) for v in point.vertices]
    if point.new and point.onset_tau > 0.0 and mu > 0.0 and damping > 0.0 and not spring_only:
        raise ValueError("friction onset bound requires spring-only load with contact damping")
    raw_nodes = [int(point.node), *vertices]
    by_spin = {} if spin is None else dict(zip(spin[0], spin[2]))
    radius = _norm_upper(
        material_residual(
            np.asarray(coordinates)[list(point.vertices)],  # type: ignore[index]
            point.weights,
            point.position,
        )
    )
    raw_g = [1.0, *(abs(float(w)) for w in point.weights)]
    raw_c = [0.0, *(mul(radius, 0.0 if spin is None else float(by_spin[v])) for v in vertices)]
    if spin is None and (kt != 0.0 or any(float(v) != 0.0 for v in law.friction)):
        raise ValueError("friction comparison requires its material spin")
    nodes = list(dict.fromkeys(raw_nodes))
    g, correction = dict.fromkeys(nodes, 0.0), dict.fromkeys(nodes, 0.0)
    for n, x, y in zip(raw_nodes, raw_g, raw_c):
        g[n], correction[n] = add(g[n], x), add(correction[n], y)
    error: dict[int, float]
    error, differential = ({}, None)
    if getattr(point, "history", None) is not None and mu > 0.0 and kt > 0.0:
        error, differential = _finite_history_error(
            point,
            coordinates,
            increment,
            spin,  # type: ignore[arg-type]
            history_spin,
            chart_cache,
            chart_differential_cache,
            previous_coordinates=previous_coordinates,
        )
    if (
        damping > 0.0 or strict_interior_chart(point.weights, point.xieta)
    ) and differential is None:
        prepared = (
            None if chart_cache is None else chart_cache.get((int(point.node), tuple(vertices)))
        )
        if prepared is None:
            prepared = prepare_closest_chart(
                vertices, point.weights, coordinates, point.node, point.xieta
            )
        data, exponent = prepared
        norms = (
            None
            if chart_differential_cache is None
            else chart_differential_cache.get((int(point.node), tuple(vertices)))
        )
        differential = (data, exponent, _differentiate_chart(data) if norms is None else norms)
    active_geometry = any(float(v) != 0.0 for v in law.friction)
    normal_force = None
    if active_geometry:
        try:
            spring = float(law.spring)
            normal_force = max(
                mul(kn, max(float(point.penetration), 0.0)),
                math.nextafter(spring, math.inf) if spring else 0.0,
            )
        except ValueError:
            pass
    geom_nodes, G, normal_G = (
        geometry_envelope(
            point,
            law,
            coordinates,
            spin,  # type: ignore[arg-type]
            frame_cache,
            chart_cache,
            normal_force,
            differential=differential,
        )
        if active_geometry
        else ((), None, None)
    )
    for n in geom_nodes:
        if n not in g:
            nodes.append(n)
            g[n] = correction[n] = 0.0
    for n in error:
        if n not in g:
            nodes.append(n)
            g[n] = correction[n] = 0.0
    # Merge any repeated physical anchors before mass contraction.
    symmetric = alternative = None
    if active_geometry:
        geometry = np.zeros((len(nodes), len(nodes)))
        index = {n: i for i, n in enumerate(nodes)}
        for i, ni in enumerate(geom_nodes):
            for j, nj in enumerate(geom_nodes):
                at, bt = index[ni], index[nj]
                geometry[at, bt] = add(geometry[at, bt], float(G[i, j]))  # type: ignore[index]
        symmetric = np.empty_like(geometry)
        for i in range(len(nodes)):
            for j in range(len(nodes)):
                symmetric[i, j] = add(mul(0.5, geometry[i, j]), mul(0.5, geometry[j, i]))
        if normal_G is not None:
            try:
                normal_geometry = np.zeros_like(geometry)
                for i, ni in enumerate(geom_nodes):
                    for j, nj in enumerate(geom_nodes):
                        at, bt = index[ni], index[nj]
                        normal_geometry[at, bt] = add(
                            normal_geometry[at, bt], float(normal_G[i, j])
                        )
                alternative = np.array(
                    [
                        [
                            add(
                                float(symmetric[i, j]),
                                add(
                                    mul(0.5, float(normal_geometry[i, j])),
                                    mul(0.5, float(normal_geometry[j, i])),
                                ),
                            )
                            for j in range(len(nodes))
                        ]
                        for i in range(len(nodes))
                    ]
                )
            except ValueError:
                alternative = None
    sg = sh = sc = 0.0
    h = {}
    for n in nodes:
        h[n] = add(g[n], correction[n])
        sg, sh, sc = add(sg, g[n]), add(sh, h[n]), add(sc, correction[n])
    mu_kn = mul(mu, kn) if coupled else 0.0
    onset_coupling = _onset_fraction_coupling(point, kt) if mu > 0.0 else 0.0
    mu_c = mul(mu, damping) if coupled and not spring_only else 0.0
    base_c = damping
    if mu_c:
        base_c = math.nextafter(math.hypot(damping, mu_c), math.inf)
    krows, crows = [], []
    for i, n in enumerate(nodes):
        k = add(mul(mul(kn, g[n]), sg), mul(mul(kt, h[n]), sh))
        if mu_kn:
            k = add(k, mul(mul(0.5, mu_kn), add(mul(h[n], sg), mul(g[n], sh))))
        if symmetric is not None:
            for value in symmetric[i]:
                k = add(k, float(value))
        c = mul(mul(base_c, g[n]), sg)
        if mu_c:
            c = add(c, mul(mul(mu_c, correction[n]), sg))
        krows.append(k)
        crows.append(c)
    # Both candidates bound the same symmetric positive tangent. Select one
    # whole row vector; entrywise mixing of Loewner majorants is not
    # proved.
    isotropic_stiffness_bound = None
    if alternative is not None:
        try:
            isotropic_stiffness_bound = max(
                kt, math.nextafter(math.hypot(kn, mu_kn), math.inf) if coupled else kn
            )
            alternate_rows = []
            for i, n in enumerate(nodes):
                extra = add(add(mul(g[n], sc), mul(correction[n], sg)), mul(correction[n], sc))
                k = add(mul(mul(isotropic_stiffness_bound, g[n]), sg), mul(kt, extra))
                if mu_kn:
                    k = add(k, mul(mul(0.5, mu_kn), add(mul(correction[n], sg), mul(g[n], sc))))
                for value in alternative[i]:
                    k = add(k, float(value))
                alternate_rows.append(k)
            if all(a <= b for a, b in zip(alternate_rows, krows)):
                krows = alternate_rows
        except ValueError:
            pass
    if onset_coupling:
        # Add AFTER choosing a whole majorant: neither the tighter
        # isotropic bound nor the primary comparison may discard this
        # separate derivative.
        for i, n in enumerate(nodes):
            extra = mul(mul(0.5, onset_coupling), add(mul(h[n], sg), mul(g[n], sh)))
            krows[i] = add(krows[i], extra)
    if error:
        se = 0.0
        for n in nodes:
            se = add(se, error.get(n, 0.0))
        for i, n in enumerate(nodes):
            delta = mul(mul(0.5, kt), add(mul(h[n], se), mul(error.get(n, 0.0), sh)))
            krows[i] = add(krows[i], delta)
    residual = (
        _interior_residual_matrix(vertices, point.node, nodes, g, h, kn, mu_kn, differential)
        if differential is not None
        else None
    )
    if residual is not None:
        for i in range(len(nodes)):
            for value in residual[i]:
                krows[i] = add(krows[i], float(value))
    damp_position = None
    if damping > 0.0:
        damp_position = _damping_position_matrix(
            point,
            law,
            velocity,
            nodes,
            g,
            correction,
            damping,
            mu,
            coupled,
            spring_only,
            differential,  # type: ignore[arg-type]
        )
        for i in range(len(nodes)):
            for value in damp_position[i]:
                krows[i] = add(krows[i], float(value))
    masses = [float(mass[n]) for n in nodes]
    if not all(math.isfinite(m) and m >= 0.0 for m in masses):
        raise ValueError("invalid contact oscillator mass")
    positive = [m for m in masses if m > 0.0]
    if not positive:
        return nodes, krows, crows, math.inf
    m0 = min(positive)
    g2 = q2 = 0.0
    for n, m in zip(nodes, masses):
        g2, q2 = add(g2, _mass_term(g[n], m, m0)), add(q2, _mass_term(correction[n], m, m0))
    rg = math.nextafter(math.sqrt(g2), math.inf) if g2 else 0.0
    rq = math.nextafter(math.sqrt(q2), math.inf) if q2 else 0.0
    rh = add(rg, rq)
    k = add(mul(kn, g2), mul(kt, mul(rh, rh)))
    if mu_kn:
        k = add(k, mul(mu_kn, mul(rg, rh)))
    c = mul(base_c, g2)
    if mu_c:
        c = add(c, mul(mu_c, mul(rg, rq)))
    if symmetric is not None:
        root = [_root_mass_ratio(m0, m) for m in masses]
        k = add(k, _comparison_rate(symmetric, root))
        if alternative is not None and isotropic_stiffness_bound is not None:
            try:
                cross = mul(rg, rq)
                extra = add(mul(2.0, cross), q2)
                alternate_k = add(mul(isotropic_stiffness_bound, g2), mul(kt, extra))
                if mu_kn:
                    alternate_k = add(alternate_k, mul(mu_kn, cross))
                alternate_k = add(alternate_k, _comparison_rate(alternative, root))
                k = min(k, alternate_k)
            except ValueError:
                pass
    if onset_coupling:
        k = add(k, mul(onset_coupling, mul(rg, rh)))
    if error:
        h2 = e2 = 0.0
        for n, m in zip(nodes, masses):
            h2 = add(h2, _mass_term(h[n], m, m0))
            e2 = add(e2, _mass_term(error.get(n, 0.0), m, m0))
        rhistory = math.nextafter(math.sqrt(h2), math.inf) if h2 else 0.0
        re = math.nextafter(math.sqrt(e2), math.inf) if e2 else 0.0
        k = add(k, mul(mul(kt, rhistory), re))
    if residual is not None:
        root = [_root_mass_ratio(m0, m) for m in masses]
        k = add(k, _comparison_rate(residual, root))
    if damp_position is not None:
        root = [_root_mass_ratio(m0, m) for m in masses]
        k = add(k, _comparison_rate(damp_position, root))
    return nodes, krows, crows, oscillator_step(k, c, m0)
