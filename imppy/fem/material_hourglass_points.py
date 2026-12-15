"""Eight-point material histories for selected one-point hexahedra.

Each point stores an effective Cauchy deviator [Pa, tensorial shear, global
axes], a mean-stress fluctuation pf [Pa], equivalent plastic strain and,
with damage, omega and D. hourglass_point_material repeats the cell's card
and moduli into a J2Material using the selected constitutive kernels.

The GN trial combines the supplied mean deviatoric material increment with
twelve hourglass amplitudes in the cell frame A and six enhanced normal
strains. The latter comprise three x_k normal terms and one volumetric
amplitude per mode-4 lateral pair. Their residual per reference volume is
R_m(eta) = sum_p (1/8) psi_m(p) dot sigma_p = 0. Newton uses the consistent
tangent, a minimum-norm update and a descent-only directional line search.
Identical point histories, zero pressure fluctuations and zero additional
strains recover the mean-point law; uniform strain alone does not erase
differences between point histories.

The solve holds D_n fixed: stress is d_p s_p + [d_bar p+ + p-] I, with d_p
= 1-D_p and d_bar its element mean. Damage is then advanced; published
stress uses D_(n+1), and R_pub records its enhanced residual for work
accounting. Point contractions have explicit accumulation orders. Newton
uses numpy.linalg.pinv(hermitian=True); its internal arithmetic order is
not fixed. Each cell's normalized enhanced residual must meet its selected
tolerance, alongside the point return-map checks. Nonfinite stress, a law
event, failed descent or nonconvergence raises an error identifying the
cells; the caller agrees failures across ranks.

This module and the physical/material hourglass laws execute in Python;
the dispatcher is covered by the regularization native source stamp.
Configuration rejects thermal coupling, hyper and the Jaumann rate.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.constitutive.johnson_cook import JcGpParams, _jc_hardening
from imppy.constitutive.material import J2Material
from imppy.constitutive.plastic_return import jc_rate_tangent
from imppy.regncontrol import hourglass_physical as hp

if TYPE_CHECKING:
    from types import SimpleNamespace
    from typing import Literal, NotRequired, TypedDict

    from imppy.constitutive.damage import BlockPartition, DamageResult, DamageState, ResolvedDamage
    from imppy.constitutive.hypo_return import HypoReturn
    from imppy.constitutive.kernels import ConstitutiveKernels

    class PointDamage(TypedDict):
        params: ResolvedDamage
        weights: npt.NDArray[np.float64]
        lanes: npt.NDArray[np.bool_]
        blocks: BlockPartition
        J: npt.NDArray[np.float64]

    class _Evaluation(TypedDict):
        """One Newton evaluation on the selected cells."""

        sigma: npt.NDArray[np.float64]
        sigma_global: npt.NDArray[np.float64]
        ret: HypoReturn
        s_trial_local: npt.NDArray[np.float64]
        pf: npt.NDArray[np.float64]
        p_point: npt.NDArray[np.float64]
        sub: J2Material
        point_indices: npt.NDArray[np.int64]
        scale: npt.NDArray[np.float64]
        tol: npt.NDArray[np.float64]
        eps: npt.NDArray[np.float64]

    class PointResult(TypedDict):
        """Converged point data before the caller accepts the trial."""

        state: dict[str, npt.NDArray[np.float64]]
        sigma_res: npt.NDArray[np.float64]
        eta: npt.NDArray[np.float64]
        ret: SimpleNamespace
        iterations: npt.NDArray[np.int64]
        residual: npt.NDArray[np.float64]
        tolerance: npt.NDArray[np.float64]
        d_eps_local: npt.NDArray[np.float64]
        p_point: npt.NDArray[np.float64]
        d_n: npt.NDArray[np.float64]
        dbar: npt.NDArray[np.float64]
        damage_result: NotRequired[DamageResult]
        d_eps: NotRequired[npt.NDArray[np.float64]]
        sigma: npt.NDArray[np.float64]
        sigma_local: npt.NDArray[np.float64]
        mean: npt.NDArray[np.float64]
        mean_local: npt.NDArray[np.float64]
        S: npt.NDArray[np.float64]
        residual_published: npt.NDArray[np.float64]


if TYPE_CHECKING:
    from typing import overload

POINTS = 8  # Gauss points of the material-hourglass points per cell
STRENGTH = ("A", "B", "n", "C", "m", "epsdot0", "eqp_cap", "eqp_calib")
DAMAGE = ("D1", "D2", "D3", "D4", "D5")


if TYPE_CHECKING:

    @overload
    def repeat_points(values: None, points: int = ...) -> None: ...
    @overload
    def repeat_points(values: npt.ArrayLike, points: int = ...) -> npt.NDArray[Any]: ...


def repeat_points(values: npt.ArrayLike | None, points: int = POINTS) -> npt.NDArray[Any] | None:
    """Repeat each cell's value into slots [points*c, points*(c+1))."""
    return None if values is None else np.repeat(np.asarray(values), points, axis=-1)


def select_parameters(jc: JcGpParams, indices: npt.NDArray[np.int64]) -> JcGpParams:
    """Gather point cards, preserving absent damage data."""

    def optional(values: npt.NDArray[np.float64] | None) -> npt.NDArray[np.float64] | None:
        return None if values is None else np.asarray(values)[indices]

    return JcGpParams(
        A=np.asarray(jc.A)[indices],
        B=np.asarray(jc.B)[indices],
        n=np.asarray(jc.n)[indices],
        C=np.asarray(jc.C)[indices],
        m=np.asarray(jc.m)[indices],
        epsdot0=np.asarray(jc.epsdot0)[indices],
        eqp_cap=np.asarray(jc.eqp_cap)[indices],
        eqp_calib=np.asarray(jc.eqp_calib)[indices],
        D1=optional(jc.D1),
        D2=optional(jc.D2),
        D3=optional(jc.D3),
        D4=optional(jc.D4),
        D5=optional(jc.D5),
    )


def hourglass_point_parameters(jc: JcGpParams, points: int = POINTS) -> JcGpParams:
    """Repeat the cell card at hourglass integration points."""
    fields = {name: repeat_points(getattr(jc, name), points) for name in STRENGTH}
    fields.update({name: repeat_points(getattr(jc, name), points) for name in DAMAGE})
    return JcGpParams(**fields)


def hourglass_point_material(law: J2Material, points: int = POINTS) -> J2Material:
    """Build a second J2Material over the material-hourglass points layout.

    The bundle's law object is not touched.
    """
    return J2Material(
        law.kernels,
        repeat_points(law.mu, points),
        repeat_points(law.kappa, points),
        hourglass_point_parameters(law.strength, points),
        law.j_comp_min,
        law.j_min,
    )


GAUSS = np.array(
    [[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], dtype=float
) / np.sqrt(3.0)
WEIGHT = 1.0 / POINTS  # point weight over V0


def _assumed(
    points: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """Return PHI (12, 8) / COMP: assumed hourglass strain amplitudes."""
    phi = np.zeros((12, POINTS))
    comp = np.zeros(12, dtype=int)
    for k, ((ia, aa), (ib, ab)) in hp.BENDING_PAIRS.items():
        phi[4 * ia + aa] = points[:, k]
        comp[4 * ia + aa] = ia
        phi[4 * ib + ab] = points[:, k]
        comp[4 * ib + ab] = ib
    for k, ((i, j), _) in hp.TWIST_SHEARS.items():
        phi[hp.TWIST_SLOT[k]] = points[:, k]
        comp[hp.TWIST_SLOT[k]] = hp.SHEAR_SLOT[(i, j)]
    for i in range(3):
        j, n = [m for m in range(3) if m != i]
        phi[4 * i + 3] = points[:, j] * points[:, n]
        comp[4 * i + 3] = i
    return phi, comp


def _enhanced(points: npt.NDArray[np.float64], form: str) -> npt.NDArray[np.float64]:
    """Return (m, 8, 3) enhanced normal-strain modes at the eight points.

    The six-mode basis combines three x_k normal terms with one equally
    straining lateral pair for each mode-4 pattern. Its trace map has full
    rank at the quadrature points; it cannot independently relax both
    lateral strains in a combined plastic state. The public
    material-hourglass route uses this basis and reports that approximation
    explicitly.

    The low-level nine-mode basis separates those lateral strains; twelve
    adds the xi*eta*zeta normal terms. These larger bases admit trace-free
    internal combinations and are not the production material-hourglass
    law.
    """
    x = [points[:, k] for k in range(3)]
    modes = []
    for k in range(3):
        m = np.zeros((POINTS, 3))
        m[:, k] = x[k]
        modes.append(m)
    for i in range(3):
        j, n = [c for c in range(3) if c != i]
        if form == "six":
            m = np.zeros((POINTS, 3))
            m[:, j] = x[j] * x[n]
            m[:, n] = x[j] * x[n]
            modes.append(m)
        else:
            for lateral in (j, n):
                m = np.zeros((POINTS, 3))
                m[:, lateral] = x[j] * x[n]
                modes.append(m)
    if form == "twelve":
        for i in range(3):
            m = np.zeros((POINTS, 3))
            m[:, i] = x[0] * x[1] * x[2]
            modes.append(m)
    if form not in ("six", "nine", "twelve"):
        raise ValueError(form)
    return np.array(modes)


PHI, COMP = _assumed(GAUSS)
ENHANCED = _enhanced(GAUSS, "six")
ENHANCED_9 = _enhanced(GAUSS, "nine")  # alternative low-level mode basis
ENHANCED_12 = _enhanced(GAUSS, "twelve")  # alternative low-level mode basis
FIT = (PHI**2 * WEIGHT).sum(
    axis=1
)  # (12,) the Gauss weights of the physical law's amplitudes: 1/3, 1/9 (= W0/V0)
# The enhanced Newton tolerance is ten times the law's per-point target
# (imppy/constitutive/plastic_return.py, tol_res_rel = 1e-10). The enhanced
# solve uses a 1e-9 target.
TOLERANCE = 1e-9


def ordered_sum(terms: Iterable[npt.NDArray[np.float64]]) -> npt.NDArray[np.float64]:
    """Return the sum of equally shaped arrays in the given order."""
    acc = None
    for t in terms:
        acc = t if acc is None else acc + t
    if acc is None:
        raise ValueError("ordered_sum requires at least one array")
    return acc


def strain_amplitudes(
    b2: npt.NDArray[np.float64], dq: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return (ne, 12) strain amplitude increments Bt dq, fixed order."""
    Bt = hp.strain_map(b2)
    return ordered_sum(Bt[:, :, j] * dq[:, j][:, None] for j in range(12))


def field(
    amplitudes: npt.NDArray[np.float64],
    functions: npt.NDArray[np.float64],
    components: npt.NDArray[np.int64],
) -> npt.NDArray[np.float64]:
    """Return the (ne, 8, 6) point field of amplitudes on functions."""
    out = np.zeros((len(amplitudes), POINTS, 6))
    for m in range(len(components)):
        out[:, :, components[m]] += amplitudes[:, m][:, None] * functions[m][None, :]
    return out


def conjugate(
    sigma: npt.NDArray[np.float64],
    functions: npt.NDArray[np.float64],
    components: npt.NDArray[np.int64],
) -> npt.NDArray[np.float64]:
    """Return the (ne, m) work conjugates per unit V0, in a fixed order."""
    return np.stack(
        [
            WEIGHT
            * ordered_sum(sigma[:, p, components[m]] * functions[m][p] for p in range(POINTS))
            for m in range(len(components))
        ],
        axis=1,
    )


def enhanced_field(
    eta: npt.NDArray[np.float64], M: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return the (ne, 8, 6) enhanced strain field of eta on modes M."""
    out = np.zeros((len(eta), POINTS, 6))
    out[:, :, :3] = ordered_sum(eta[:, m][:, None, None] * M[m][None] for m in range(len(M)))
    return out


def enhanced_conjugate(
    sigma: npt.NDArray[np.float64], M: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return the (ne, m) enhanced residual, summed in a fixed order."""
    return np.stack(
        [
            WEIGHT
            * ordered_sum(sigma[:, p, c] * M[m, p, c] for p in range(POINTS) for c in range(3))
            for m in range(len(M))
        ],
        axis=1,
    )


def enhanced_jacobian(
    D: npt.NDArray[np.float64], M: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return (ne, m, m) WEIGHT sum_p M[:,p]^T D_p M[:,p], fixed order."""
    weight = WEIGHT
    terms = (
        M[None, :, p, c, None] * D[:, p, c, d][:, None, None] * M[None, None, :, p, d]
        for p in range(POINTS)
        for c in range(3)
        for d in range(3)
    )
    if (
        type(D) is np.ndarray
        and type(M) is np.ndarray
        and D.dtype == M.dtype == np.float64
        and D.ndim == 4
        and D.shape[1:] == (POINTS, 3, 3)
        and D.flags.c_contiguous
        and M.ndim == 3
        and M.shape[1:] == (POINTS, 3)
        and M.flags.c_contiguous
    ):
        result = next(terms)  # Each product is private; caller arrays remain untouched.
        for term in terms:
            result += term
            del term  # Release it before the generator forms the next product.
    else:
        result = ordered_sum(terms)
    return weight * result


def rowdot(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """(n,) sum over the last axis of a * b in a fixed order."""
    return ordered_sum(a[:, k] * b[:, k] for k in range(a.shape[1]))


def matvec(P: npt.NDArray[np.floating], r: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """(n, m) P r for stacks P (n, m, m), r (n, m), in a fixed order."""
    return ordered_sum(P[:, :, k] * r[:, k][:, None] for k in range(P.shape[2]))


def to_point_components(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """(cells, 8, 6) -> (6, 8*cells), retaining cell-major point order.

    Rows are tensorial Voigt components (11, 22, 33, 12, 23, 13).
    """
    return np.ascontiguousarray(x.reshape(-1, 6).T)


def from_point_components(c: npt.NDArray[np.float64], ne: int) -> npt.NDArray[np.float64]:
    """Convert (6, 8*ne) back to (ne, 8, 6), as contiguous storage."""
    return np.ascontiguousarray(c.T).reshape(ne, POINTS, 6)


def von_mises_points(
    kern: "ConstitutiveKernels", stress_components: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return the bundle's von Mises from (6, n) tensorial components."""
    n = stress_components.shape[1]
    S = np.zeros((n, 3, 3))
    for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))):
        S[:, i, j] = stress_components[k]
        S[:, j, i] = stress_components[k]
    stress: npt.NDArray[np.float64] = kern.von_mises(S)
    return stress


def consistent_slope(
    law8: J2Material,
    eqp_old: npt.NDArray[np.float64],
    dep: npt.NDArray[np.float64],
    dt: float,
    use_rate: bool,
) -> npt.NDArray[np.float64]:
    """Return H at the converged return, as the solver evaluates it.

    Only the Newton's convergence rate depends on it; the solution is
    defined by the residual.
    """
    jc = law8.strength
    ep = eqp_old + dep
    k = law8.kernels
    term1 = _jc_hardening(ep, A=jc.A, B=jc.B, n=jc.n, cap=jc.eqp_cap)
    d_term1 = k.jc_dsigma(ep, jc.B, jc.n, jc.eqp_cap)
    rate_tangent: float | npt.NDArray[np.float64]
    if use_rate:
        ln_rate = k.jc_ln_rate(dep, dt, jc.epsdot0)
        term2 = np.maximum(1.0 + jc.C * ln_rate, 1.0)
        rate_tangent = jc_rate_tangent(term1, jc.C, dep, ln_rate > 0.0)
    else:
        term2, rate_tangent = 1.0, 0.0
    slope: npt.NDArray[np.float64] = d_term1 * term2 + rate_tangent
    return slope


def point_tangent(
    law8: J2Material,
    ret: "HypoReturn",
    trial_stress_components: npt.NDArray[np.float64],
    eqp_old: npt.NDArray[np.float64],
    dt: float,
    use_rate: bool,
    K: npt.NDArray[np.float64],
    ne: int,
    dev_factor: float | npt.NDArray[np.float64] = 1.0,
    vol_factor: float | npt.NDArray[np.float64] = 1.0,
) -> npt.NDArray[np.float64]:
    """Return the (ne, 8, 3, 3) consistent tangent on the NORMAL strains.

    K 1(x)1 + 2 mu theta (I - 1(x)1/3) - 2 mu theta_bar n(x)n, theta = the
    return's scale, theta_bar = theta - H/(3 mu + H) on the plastic set
    (Simo-Hughes Box 3.2), 0 elsewhere; n the unit normal of the trial
    deviator (tensorial norm over all six components).

    With damage at fixed D_n the residual's stress is d_p s_p + [d_bar
    max(p, 0) + min(p, 0)] I: dev_factor = d_p and vol_factor = d_bar
    (p > 0) or 1 (p <= 0), per point, scale the two parts.
    """
    mu = law8.mu
    theta = ret.scale
    H = np.where(ret.mask_pl, consistent_slope(law8, eqp_old, ret.dep, dt, use_rate), 0.0)
    theta_bar = np.where(ret.mask_pl, theta - H / (3.0 * mu + H), 0.0)
    norm = np.sqrt(
        (trial_stress_components[:3] ** 2).sum(axis=0)
        + 2.0 * (trial_stress_components[3:] ** 2).sum(axis=0)
    )
    nN = trial_stress_components[:3] / np.where(
        norm > 0, norm, 1.0
    )  # (3, n) normal components of the unit normal
    one = np.ones((3, 3))
    eye3 = np.eye(3)
    dev = (2.0 * mu * theta)[:, None, None] * (eye3 - one / 3.0)
    radial = (2.0 * mu * theta_bar)[:, None, None]
    if (
        type(dev) is np.ndarray
        and type(radial) is np.ndarray
        and type(nN) is np.ndarray
        and dev.dtype == radial.dtype == nN.dtype == np.float64
        and dev.ndim == 3
        and dev.shape[1:] == (3, 3)
        and dev.flags.c_contiguous
        and radial.shape == (dev.shape[0], 1, 1)
        and nN.shape == (3, dev.shape[0])
    ):
        direction = nN.T[:, :, None] * nN.T[:, None, :]
        np.multiply(radial, direction, out=direction)
        np.subtract(dev, direction, out=dev)
        del direction
    else:
        dev = dev - radial * (nN.T[:, :, None] * nN.T[:, None, :])
    volumetric = (np.repeat(K, POINTS) * vol_factor)[:, None, None] * one
    factor = np.broadcast_to(dev_factor, mu.shape)[:, None, None]
    if (
        type(dev) is np.ndarray
        and type(volumetric) is np.ndarray
        and dev.dtype == volumetric.dtype == factor.dtype == np.float64
        and dev.flags.c_contiguous
        and volumetric.flags.c_contiguous
        and volumetric.shape == dev.shape
        and factor.shape == (*dev.shape[:1], 1, 1)
    ):
        # Both intermediates are private; caller arrays remain read-only
        # inputs.
        np.multiply(factor, dev, out=dev)
        np.add(volumetric, dev, out=dev)
        D = dev
    else:
        D = volumetric + factor * dev
    return D.reshape(ne, POINTS, 3, 3)


VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))


def voigt_to_tensor(v: npt.NDArray[np.float64], *, engineering: bool) -> npt.NDArray[np.float64]:
    """Convert (..., 6) Voigt to (..., 3, 3); engineering shears halved."""
    T = np.zeros((*v.shape[:-1], 3, 3))
    for k, (i, j) in enumerate(VOIGT):
        val = v[..., k] * 0.5 if (engineering and k >= 3) else v[..., k]
        T[..., i, j] = val
        T[..., j, i] = val
    return T


def tensor_to_voigt(T: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """(..., 3, 3) -> (..., 6) tensorial components."""
    return np.stack([T[..., i, j] for i, j in VOIGT], axis=-1)


def _mm(A: npt.NDArray[np.float64], B: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return A @ B on broadcast 3 x 3 stacks, as a fixed-order sum."""
    return ordered_sum(A[..., :, k : k + 1] * B[..., k : k + 1, :] for k in range(3))


def rotate(
    T: npt.NDArray[np.float64], A: npt.NDArray[np.float64], *, to_local: bool
) -> npt.NDArray[np.float64]:
    """Rotate tensors by frames A: local = A^T T A, global = A T A^T."""
    Ab = A[:, None, :, :]
    At = np.swapaxes(Ab, -1, -2)
    return _mm(_mm(At, T), Ab) if to_local else _mm(_mm(Ab, T), At)


def rotate_voigt(
    v: npt.NDArray[np.float64], A: npt.NDArray[np.float64], *, to_local: bool
) -> npt.NDArray[np.float64]:
    """Rotate (ne, 8, 6) Voigt components between global and local axes."""
    return tensor_to_voigt(rotate(voigt_to_tensor(v, engineering=False), A, to_local=to_local))


def point_mean(sigma: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Mean over the eight point slots of a (cells, 8, ...) array.

    The fixed tree ((0+1)+(2+3))+((4+5)+(6+7)) is batch-independent.
    With finite intermediate sums, a uniform field is reproduced exactly,
    so sigma minus its mean is zero there.
    """
    s = sigma
    return (
        ((s[:, 0] + s[:, 1]) + (s[:, 2] + s[:, 3])) + ((s[:, 4] + s[:, 5]) + (s[:, 6] + s[:, 7]))
    ) / POINTS


def _descent_step(
    evaluate: Callable[..., Any],
    eta: npt.NDArray[np.float64],
    cells: npt.NDArray[np.int64],
    d: npt.NDArray[np.float64],
    g0: npt.NDArray[np.float64],
    M: npt.NDArray[np.float64],
    line_search: int,
) -> "tuple[npt.NDArray[np.float64], _Evaluation, npt.NDArray[np.float64], npt.NDArray[np.bool_]]":
    """Find the descent step and retain its full-step trial evaluation.

    Here phi'(t) = R(eta + t d).d. Accept phi'(t) <= 0, or a full step
    within tolerance. The safeguarded secant brackets phi' on [0, 1],
    targeting -|phi'(0)|/2 <= phi'(t) <= 0 within the search limit. Keep a
    positive descent point if that limit is reached.
    """
    full_trial_evaluation = evaluate(eta[cells] + d, cells)
    full_trial_residual = enhanced_conjugate(full_trial_evaluation["sigma"], M)
    g1 = rowdot(full_trial_residual, d)
    full_trial_converged = (
        np.abs(full_trial_residual).max(axis=1) / full_trial_evaluation["scale"]
        <= full_trial_evaluation["tol"]
    )
    t = np.ones(len(cells))
    lo, hi = np.zeros(len(cells)), np.ones(len(cells))
    glo, ghi = g0.copy(), g1.copy()
    need = (g1 > 0.0) & ~full_trial_converged
    t[need] = 0.0
    for _ in range(line_search):
        if not np.any(need):
            break
        idx = np.where(need)[0]
        span = hi[idx] - lo[idx]
        tm = lo[idx] - glo[idx] * span / np.where(
            ghi[idx] - glo[idx] != 0, ghi[idx] - glo[idx], 1.0
        )  # secant
        tm = np.clip(tm, lo[idx] + 0.1 * span, hi[idx] - 0.1 * span)  # safeguard
        gm = rowdot(
            enhanced_conjugate(
                evaluate(eta[cells[idx]] + tm[:, None] * d[idx], cells[idx])["sigma"], M
            ),
            d[idx],
        )
        neg = gm <= 0.0
        lo[idx] = np.where(neg, tm, lo[idx])
        glo[idx] = np.where(neg, gm, glo[idx])
        hi[idx] = np.where(neg, hi[idx], tm)
        ghi[idx] = np.where(neg, ghi[idx], gm)
        t[idx] = lo[idx]
        need[idx] = ~(neg & (gm >= -0.5 * np.abs(g0[idx])))
    if np.any(t <= 0.0):
        raise RuntimeError(
            "material-hourglass points: no descent point on [0, 1] for cells "
            f"{cells[t <= 0.0].tolist()}"
        )
    return t, full_trial_evaluation, full_trial_residual, full_trial_converged


def _degrade_point_stress(
    s_dev: npt.NDArray[np.float64],
    p_point: npt.NDArray[np.float64],
    d: npt.NDArray[np.float64],
    dbar: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Return d s + [d_bar max(p, 0) + min(p, 0)] I on point tensors."""
    out = s_dev * d[:, :, None]
    pp = np.maximum(p_point, 0.0)
    out[:, :, :3] += (dbar * pp + (p_point - pp))[:, :, None]
    return out


class _PointTrial:
    """Call-local point inputs and one ordered material selection.

    Evaluation holds damage fixed at D_n. Trial finalization applies damage
    only after the enhanced solve; neither stage commits the caller's
    history.
    """

    def __init__(
        self,
        law8: J2Material,
        state: dict[str, npt.NDArray[np.float64]],
        *,
        Ddev: npt.ArrayLike,
        dR: npt.ArrayLike,
        A: npt.NDArray[np.float64],
        de: npt.NDArray[np.float64],
        p_cell: npt.NDArray[np.float64],
        K: npt.NDArray[np.float64],
        dt: float,
        use_rate: bool,
        allow: npt.NDArray[np.bool_],
        active: npt.NDArray[np.bool_],
        damage: "PointDamage | None",
        enhanced: npt.NDArray[np.float64] | None,
        tol: float,
    ) -> None:
        self.M = ENHANCED if enhanced is None else enhanced
        self.rcond = (
            len(self.M) * np.finfo(float).eps
        )  # max(M, N) eps; pinv's default changed in NumPy 2
        self.ne = len(de)
        self.kern = law8.kernels
        self.hg = field(de, PHI, COMP)  # local, engineering shear
        self.hg_volume = self.hg[:, :, 0] + self.hg[:, :, 1] + self.hg[:, :, 2]
        self.point_deviatoric_rate = np.repeat(np.asarray(Ddev, dtype=float), POINTS, axis=0)
        self.point_rotation_increment = np.repeat(np.asarray(dR, dtype=float), POINTS, axis=0)
        self.s_old = to_point_components(state["s"])
        self.point_plastic_strain = state["eqp"].reshape(-1)
        if damage is None:
            self.d_n, self.dbar_n = np.ones((self.ne, POINTS)), np.ones((self.ne, POINTS))
        else:
            self.d_n = 1.0 - state["D"]
            self.dbar_n = self.kern.element_degradation(
                self.d_n.reshape(-1), damage["weights"], damage["blocks"]
            ).reshape(self.ne, POINTS)
        self.law8, self.state, self.A, self.p_cell, self.K = law8, state, A, p_cell, K
        self.dt, self.use_rate, self.allow, self.active = dt, use_rate, allow, active
        self.material_batch: tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], J2Material] | None
        self.damage, self.tol, self.material_batch = damage, tol, None

    def evaluate(self, eta: npt.NDArray[np.float64], cells: npt.NDArray[np.int64]) -> "_Evaluation":
        """Evaluate eta (len(cells), m) at fixed point inputs."""
        kern, law8, state, dt = self.kern, self.law8, self.state, self.dt
        n = len(cells)
        enh = enhanced_field(eta, self.M)
        eps_local = self.hg[cells] + enh
        eps_global = voigt_to_tensor(eps_local, engineering=True)
        frame = self.A[cells]
        eps_global = rotate(eps_global, frame, to_local=False)
        if self.material_batch is None or not np.array_equal(cells, self.material_batch[0]):
            point_indices = (cells[:, None] * POINTS + np.arange(POINTS)[None, :]).reshape(-1)
            sub = J2Material(
                kern,
                law8.mu[point_indices],
                law8.kappa[point_indices],
                select_parameters(law8.strength, point_indices),
                law8.j_comp_min,
                law8.j_min,
            )
            self.material_batch = cells.copy(), point_indices, sub
        _, point_indices, sub = self.material_batch
        # Add hourglass/enhanced increments to the supplied mean material
        # rate. The trial removes their trace; that part advances pf below.
        # With zero added increments and identical histories, use the
        # mean-point law.
        D_point = self.point_deviatoric_rate[point_indices] + eps_global.reshape(-1, 3, 3) / dt
        del eps_global
        s_trial = np.empty((6, len(point_indices)))
        s_trial, seq = kern.trial_stress(
            tuple(np.ascontiguousarray(c) for c in self.s_old[:, point_indices]),
            D_point,
            sub.mu,
            dt,
            np.ones(len(point_indices)),
            rate="gn",
            rotation=self.point_rotation_increment[point_indices],
            out=s_trial,
        )
        del D_point
        ret = sub.hypo_trial(
            s_trial,
            np.asarray(seq, dtype=float).copy(),
            self.point_plastic_strain[point_indices],
            self.allow[point_indices],
            self.active[point_indices],
            dt=dt,
            use_rate=self.use_rate,
        )
        if ret.events:
            raise RuntimeError(
                f"material-hourglass points: the law reported {ret.events} at material "
                f"points of cells {cells.tolist()}"
            )
        pf = state["pf"][cells] + self.K[cells, None] * (
            self.hg_volume[cells] + enh[:, :, 0] + enh[:, :, 1] + enh[:, :, 2]
        )
        p_point = self.p_cell[cells, None] + pf
        s_new = from_point_components(ret.s_new, n)
        effective = s_new.copy()
        effective[:, :, :3] += p_point[:, :, None]
        bad = ~np.all(np.isfinite(effective), axis=(1, 2))
        if np.any(bad):
            raise RuntimeError(
                f"material-hourglass points: non-finite point stress on cells {cells[bad].tolist()}"
            )
        sigma_global = _degrade_point_stress(s_new, p_point, self.d_n[cells], self.dbar_n[cells])
        sigma = rotate_voigt(
            sigma_global, frame if type(self.A) is np.ndarray else self.A[cells], to_local=True
        )
        s_trial_local = to_point_components(
            rotate_voigt(
                from_point_components(s_trial, n),
                frame if type(self.A) is np.ndarray else self.A[cells],
                to_local=True,
            )
        )
        del frame
        scale = np.maximum(np.abs(effective).max(axis=(1, 2)), 1.0)
        return dict(
            sigma=sigma,
            sigma_global=sigma_global,
            ret=ret,
            s_trial_local=s_trial_local,
            pf=pf,
            p_point=p_point,
            sub=sub,
            point_indices=point_indices,
            scale=scale,
            tol=np.full(n, self.tol),
            eps=eps_local,
        )

    def tangent(
        self,
        evaluation: "_Evaluation",
        cells: npt.NDArray[np.int64],
    ) -> npt.NDArray[np.float64]:
        """Return the tangent of the original full evaluated batch."""
        p_point = evaluation["p_point"].reshape(-1)
        return point_tangent(
            evaluation["sub"],
            evaluation["ret"],
            evaluation["s_trial_local"],
            self.point_plastic_strain[evaluation["point_indices"]],
            self.dt,
            self.use_rate,
            self.K[cells],
            len(cells),
            dev_factor=self.d_n[cells].reshape(-1),
            vol_factor=np.where(p_point > 0.0, self.dbar_n[cells].reshape(-1), 1.0),
        )

    def finalize_trial(
        self,
        final: dict[str, npt.NDArray[Any]],
        eta: npt.NDArray[np.float64],
        its: npt.NDArray[np.int64],
        res_norm: npt.NDArray[np.float64],
        tol_cell: npt.NDArray[np.float64],
    ) -> "PointResult":
        """Apply damage after convergence; return the uncommitted state."""
        from types import SimpleNamespace

        ne, kern, state, damage = self.ne, self.kern, self.state, self.damage
        ret = SimpleNamespace(
            s_new=final["s_new"],
            eqp=final["eqp"],
            dep=final["dep"],
            work_density=final["work_density"],
            mask_pl=final["mask_pl"],
            scale=final["scale"],
            seq=final["seq"],
            events=(),
        )
        pf, p_point = final["pf"], final["p_point"]
        s_eff = from_point_components(ret.s_new, ne)
        new_state = dict(s=s_eff, pf=pf, eqp=ret.eqp.reshape(ne, POINTS))
        dbar = self.dbar_n
        if damage is None:
            sigma_pub = final["sigma_global"]
        else:
            # Damage dissipation follows the solve at fixed D_n, on
            # plastically flowing damage points.
            jc = self.law8.strength
            flowing = np.where(ret.mask_pl & damage["lanes"])[0]
            dep = ret.dep[flowing]
            res = kern.damage_step(
                damage["params"],
                _damage_state(state),
                idx=flowing,
                dep=dep,
                dt=self.dt,
                ep_old=self.point_plastic_strain[flowing],
                q=(ret.scale * ret.seq)[flowing],
                p=p_point.reshape(-1)[flowing],
                J=np.repeat(damage["J"], POINTS)[flowing],
                ln_rate_strength=(
                    kern.jc_ln_rate(dep, self.dt, jc.epsdot0[flowing]) if self.use_rate else None
                ),
            )
            if np.any(res.bad):
                raise RuntimeError(f"material-hourglass points: damage trial: {res.reason}")
            new_state["omega"] = res.omega.reshape(ne, POINTS)
            new_state["D"] = res.D.reshape(ne, POINTS)
            d_new = 1.0 - new_state["D"]
            dbar_new = kern.element_degradation(
                d_new.reshape(-1), damage["weights"], damage["blocks"]
            ).reshape(ne, POINTS)
            sigma_pub = _degrade_point_stress(s_eff, p_point, d_new, dbar_new)
            dbar = dbar_new  # published mean degradation at D_n+1
        sigma_local = rotate_voigt(sigma_pub, self.A, to_local=True)
        mean_local = point_mean(sigma_local)
        out: PointResult = dict(
            state=new_state,
            sigma_res=final["sigma"],
            eta=eta,
            ret=ret,
            iterations=its,
            residual=res_norm,
            tolerance=tol_cell,
            d_eps_local=final["eps"],
            p_point=p_point,
            d_n=self.d_n,
            dbar=dbar,
            sigma=sigma_pub,
            sigma_local=sigma_local,
            mean=point_mean(sigma_pub),
            mean_local=mean_local,
            S=conjugate(sigma_local - mean_local[:, None, :], PHI, COMP) / FIT[None, :],
            residual_published=enhanced_conjugate(sigma_local, self.M),
        )
        if damage is not None:
            out["damage_result"] = res
        return out


def _retained_values(
    values: npt.NDArray[Any], mask: npt.NDArray[np.bool_], complete: bool, *, axis: int = 0
) -> npt.NDArray[Any]:
    """Skip an all-true gather only for matching plain numeric arrays."""
    if (
        complete
        and type(values) is np.ndarray
        and values.dtype.kind in "bfiu"
        and values.ndim > axis
        and values.shape[axis] == len(mask)
    ):
        return values
    return values[:, mask] if axis else values[mask]


def _solve_enhanced(
    trial: "_PointTrial", iterations: int, line_search: int, diagnostics: dict[str, Any] | None
) -> tuple[
    dict[str, npt.NDArray[Any]],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Solve the enhanced strains at fixed damage."""
    ne, M, rcond, tol = trial.ne, trial.M, trial.rcond, trial.tol
    evaluate = trial.evaluate

    eta = np.zeros((ne, len(M)))
    its = np.zeros(ne, dtype=int)
    res_norm = np.zeros(ne)
    tol_cell = np.full(ne, tol)
    todo = np.arange(ne)
    # Each cell's converged evaluation is retained (at loop entry or after
    # a full Newton trial), never recomputed: the same inputs give the same
    # bits, so the result is identical and about half the elastic law calls
    # are saved
    nl = ne * POINTS
    final = dict(
        s_new=np.zeros((6, nl)),
        eqp=np.zeros(nl),
        dep=np.zeros(nl),
        work_density=np.zeros(nl),
        mask_pl=np.zeros(nl, dtype=bool),
        scale=np.ones(nl),
        seq=np.zeros(nl),
        pf=np.zeros((ne, POINTS)),
        p_point=np.zeros((ne, POINTS)),
        sigma_global=np.zeros((ne, POINTS, 6)),
        sigma=np.zeros((ne, POINTS, 6)),
        eps=np.zeros((ne, POINTS, 6)),
    )

    def retain(
        evaluation: "_Evaluation",
        cells: npt.NDArray[np.int64],
        mask: npt.NDArray[np.bool_],
    ) -> None:
        if not np.any(mask):
            return
        complete = (
            type(mask) is np.ndarray
            and mask.ndim == 1
            and mask.dtype.kind == "b"
            and bool(np.all(mask))
        )
        c = _retained_values(cells, mask, complete)
        point_mask = np.repeat(mask, POINTS)
        point_indices = _retained_values(evaluation["point_indices"], point_mask, complete)
        ret = evaluation["ret"]
        final["s_new"][:, point_indices] = _retained_values(ret.s_new, point_mask, complete, axis=1)
        for f in ("eqp", "dep", "work_density", "mask_pl", "scale", "seq"):
            final[f][point_indices] = _retained_values(getattr(ret, f), point_mask, complete)
        key: Literal["pf", "p_point", "sigma_global", "sigma", "eps"]
        for key in ("pf", "p_point", "sigma_global", "sigma", "eps"):
            final[key][c] = _retained_values(evaluation[key], mask, complete)

    for it in range(iterations):
        evaluation = evaluate(eta[todo], todo)
        R = enhanced_conjugate(evaluation["sigma"], M)
        res_norm[todo] = np.abs(R).max(axis=1) / evaluation["scale"]
        tol_cell[todo] = evaluation["tol"]
        done = res_norm[todo] <= evaluation["tol"]
        its[todo] = it
        retain(evaluation, todo, done)
        if np.all(done):
            todo = todo[:0]
            break
        D = trial.tangent(evaluation, todo)
        del (
            evaluation
        )  # Converged fields are copied into final; the tangent has consumed the evaluation.
        keep = ~done
        cells, Rk = todo[keep], R[keep]
        Jk = enhanced_jacobian(D[keep], M)
        del D, R
        if diagnostics is not None:
            diagnostics.setdefault("singular_values", []).append(
                np.linalg.svd(Jk, compute_uv=False)
            )
        d = -matvec(np.linalg.pinv(Jk, rcond=rcond, hermitian=True), Rk)  # minimum-norm Newton step
        del Jk
        g0 = rowdot(Rk, d)
        stuck = ~(g0 < 0.0)  # d = 0 with R != 0, or no descent: the Newton cannot progress
        if np.any(stuck):
            raise RuntimeError(
                f"material-hourglass points: no descent direction on cells {cells[stuck].tolist()} "
                f"(residual {res_norm[cells[stuck]].max():.3e}, tolerance "
                f"{tol_cell[cells[stuck]].max():.1e})"
            )
        t, full_trial_evaluation, full_trial_residual, full_trial_converged = _descent_step(
            evaluate, eta, cells, d, g0, M, line_search
        )
        eta[cells] += t[:, None] * d
        # A converged full trial is already evaluated at the new eta (t
        # = 1: eta + 1.0 d == eta + d).
        retain_full_trial = full_trial_converged & (t == 1.0)
        res_norm[cells[retain_full_trial]] = (
            np.abs(full_trial_residual).max(axis=1) / full_trial_evaluation["scale"]
        )[retain_full_trial]
        tol_cell[cells[retain_full_trial]] = full_trial_evaluation["tol"][retain_full_trial]
        its[cells[retain_full_trial]] = it + 1
        retain(full_trial_evaluation, cells, retain_full_trial)
        del full_trial_evaluation, full_trial_residual
        todo = cells[~retain_full_trial]
        if not len(todo):
            break
    if len(todo):
        evaluation = evaluate(eta[todo], todo)
        post = np.abs(enhanced_conjugate(evaluation["sigma"], M)).max(axis=1) / evaluation["scale"]
        raise RuntimeError(
            "material-hourglass points: the enhanced Newton did not converge on cells "
            f"{todo.tolist()}: residual "
            f"{post.max():.3e} (tolerance {evaluation['tol'].max():.1e}) after "
            f"{iterations} iterations"
        )
    return final, eta, its, res_norm, tol_cell


def step_cells(
    law8: J2Material,
    state: dict[str, npt.NDArray[np.float64]],
    *,
    Ddev: npt.NDArray[np.float64],
    dR: npt.NDArray[np.float64],
    A: npt.NDArray[np.float64],
    de: npt.NDArray[np.float64],
    p_cell: npt.NDArray[np.float64],
    K: npt.NDArray[np.float64],
    dt: float,
    use_rate: bool,
    allow: npt.NDArray[np.bool_],
    active: npt.NDArray[np.bool_],
    damage: "PointDamage | None" = None,
    enhanced: npt.NDArray[np.float64] | None = None,
    iterations: int = 30,
    line_search: int = 30,
    tol: float = TOLERANCE,
    diagnostics: dict[str, Any] | None = None,
) -> "PointResult":
    """Run one uncommitted material-hourglass step for selected cells.

    state = dict(s (ne, 8, 6) effective Cauchy deviator, tensorial shear,
    GLOBAL axes; pf (ne, 8); eqp (ne, 8); with damage omega, D (ne, 8)).
    Ddev (ne, 3, 3): the mean deviatoric material increment divided by dt,
    supplied by the constitutive runtime; it need not equal the
    instantaneous spatial rate dev(sym(grad_x v)). dR (ne, 3, 3): the
    cell's GN rotation increment (the bundle's); A (ne, 3, 3): the cell's
    corotational frame at the end of the step (columns: the local axes); de
    (ne, 12): the physical law's strain amplitude increments in that frame
    (Bt dq); p_cell (ne,): the cell's mean hydrostatic Cauchy stress at the
    step end (tension positive); K (ne,): the step's bulk tangent; allow (8
    ne,) plastic-flow mask; active (8 ne,) activity weights. damage (None:
    off) = dict(params (ResolvedDamage of the 8 ne points), blocks, weights
    (damage_setup), lanes (8 ne,) bool, J (ne,)). enhanced = (m, 8, 3) mode
    fields (default ENHANCED, the six-mode set). Convergence per cell: |R|
    <= tol times the effective stress scale.

    Returns dict(state; sigma (ne, 8, 6) the published point stress,
    GLOBAL; sigma_local (the same, local axes); sigma_res (local: the
    stress the residual was solved for, at D_n); mean (ne, 6) GLOBAL;
    mean_local; S (ne, 12) the physical law's amplitudes, the Gauss fit of
    (sigma_local - mean_local); eta; ret (the law's HypoReturn on the 8 ne
    points); iterations; residual; tolerance (per cell); residual_published
    (local); d_eps_local (ne, 8, 6) the hourglass + enhanced strain
    increment, local, engineering shear; p_point; d_n; dbar (ne, 8) the
    element-mean degradation of the published stress; damage_result when
    damage is on). ret is the law's result on the 8 ne points at each
    cell's converged evaluation (s_new, eqp, dep, work_density, mask_pl,
    scale, seq). diagnostics collects the singular values of every
    factorized Jacobian ('singular_values'). Material parameters stay fixed
    during this trial. Only the most recent ordered cell selection's
    validated material batch is retained locally; no batch survives this
    call.

    Prepare the point trial, solve enhanced strains at fixed D_n, then
    apply damage and return the result. The caller owns acceptance of that
    state.
    """
    trial = _PointTrial(
        law8,
        state,
        Ddev=Ddev,
        dR=dR,
        A=A,
        de=de,
        p_cell=p_cell,
        K=K,
        dt=dt,
        use_rate=use_rate,
        allow=allow,
        active=active,
        damage=damage,
        enhanced=enhanced,
        tol=tol,
    )
    final, eta, its, res_norm, tol_cell = _solve_enhanced(
        trial, iterations, line_search, diagnostics
    )
    return trial.finalize_trial(final, eta, its, res_norm, tol_cell)


def step(
    law8: J2Material,
    state: dict[str, npt.NDArray[np.float64]],
    d_eps_mean: npt.NDArray[np.float64],
    dq: npt.NDArray[np.float64],
    b2: npt.NDArray[np.float64],
    p_cell: npt.NDArray[np.float64],
    K: npt.NDArray[np.float64],
    *,
    dt: float,
    use_rate: bool,
    allow: npt.NDArray[np.bool_],
    active: npt.NDArray[np.bool_],
    iterations: int = 30,
    line_search: int = 30,
    tol: float = TOLERANCE,
    diagnostics: dict[str, Any] | None = None,
    damage: "PointDamage | None" = None,
    enhanced: npt.NDArray[np.float64] | None = None,
) -> "PointResult":
    """Run the local-axes form (A = I, dR = I) of step_cells.

    The local reference interface: d_eps_mean (ne, 6) the mean strain
    increment (engineering shear), dq (ne, 12) the physical law's hourglass
    increments, b2 (ne, 3).

    The mean deviatoric rate is dev(d_eps_mean) / dt. Returns step_cells'
    dict with sigma / mean / S in the (identical) local = global axes and
    d_eps (ne, 8, 6) the full point strain increment.
    """
    ne = len(d_eps_mean)
    eye3 = np.broadcast_to(np.eye(3), (ne, 3, 3)).copy()
    E = voigt_to_tensor(np.asarray(d_eps_mean, dtype=float), engineering=True)
    Ddev = (E - (E[:, 0, 0] + E[:, 1, 1] + E[:, 2, 2])[:, None, None] / 3.0 * np.eye(3)) / dt
    out = step_cells(
        law8,
        state,
        Ddev=Ddev,
        dR=eye3,
        A=eye3,
        de=strain_amplitudes(b2, dq),
        p_cell=p_cell,
        K=K,
        dt=dt,
        use_rate=use_rate,
        allow=allow,
        active=active,
        damage=damage,
        enhanced=enhanced,
        iterations=iterations,
        line_search=line_search,
        tol=tol,
        diagnostics=diagnostics,
    )
    out["d_eps"] = (
        np.repeat(np.asarray(d_eps_mean, dtype=float)[:, None, :], POINTS, axis=1)
        + out["d_eps_local"]
    )
    return out


def _damage_state(state: dict[str, npt.NDArray[np.float64]]) -> "DamageState":
    from imppy.constitutive.damage import DamageState

    return DamageState(
        omega=np.ascontiguousarray(state["omega"].reshape(-1)),
        D=np.ascontiguousarray(state["D"].reshape(-1)),
    )


def damage_setup(
    names: Sequence[str],
    cards: Mapping[str, dict[str, Any]],
    V0: npt.NDArray[np.float64],
    strength: JcGpParams,
    *,
    deletion: bool = True,
    points: int = POINTS,
) -> dict[str, Any]:
    """Return dict(params, blocks, weights) for the named cards' cells."""
    from imppy.constitutive import damage as dm

    def rep(v: npt.ArrayLike) -> npt.NDArray[np.float64]:
        return np.repeat(np.asarray(v, dtype=float), points)

    dmg = [cards[n]["jc_damage"] for n in names]
    blocks = dm.block_partition(
        np.arange(len(names) + 1) * points, np.full(len(names), points), points * len(names)
    )
    weights = rep(V0) / points
    _, h_gp = dm.characteristic_length(weights, blocks)
    params = dm.DamageParams(
        D1=rep([d["D1"] for d in dmg]),
        D2=rep([d["D2"] for d in dmg]),
        D3=rep([dm.normalize_d3(d["D3"], d["convention"]) for d in dmg]),
        D4=rep([d["D4"] for d in dmg]),
        D5=rep([d["D5"] for d in dmg]),
        epsdot0=rep([d["epsdot0"] for d in dmg]),
        rate_law=np.repeat(
            np.array([dm.rate_law_code(d["rate_law"]) for d in dmg], dtype=np.int64), points
        ),
        g_f=rep([cards[n]["damage_evolution"]["G_f"] for n in names]),
        h_e=h_gp,
        strength=strength,
        deletion=bool(deletion),
    )
    return dict(
        params=dm.resolve_params(params, points * len(names)), blocks=blocks, weights=weights
    )
