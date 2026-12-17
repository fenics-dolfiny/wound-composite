"""Physical assumed-strain hourglass stabilization of one-point hexahedra.

Selected by regularization.hourglass_control = 'physical'
(imppy/regncontrol/hourglass.py); runs report its model_scope entries
(HOURGLASS_SATURATION_DECOUPLED_FROM_MEAN_STRESS,
HOURGLASS_DISSIPATION_NOT_IN_MATERIAL_STATE, HOURGLASS_SKEW_SENSITIVE,
WEDGE_VISCOUS_HOURGLASS_CONTROL). Hexahedra only: wedges keep the viscous
law of imppy/regncontrol/hourglass.py.

The hourglass strain field. On a rectangular cell
[-a1,a1]x[-a2,a2]x[-a3,a3] (V = 8 a1 a2 a3), in the cell's own axes, the
classical hourglass vectors h1 = xi eta, h2 = eta zeta, h3 = zeta xi, h4
= xi eta zeta (+-1 at the corners) interpolate the trilinear fields
h_alpha(x). The generalized hourglass strains are q_i,alpha = gamma_alpha
· u_i (direction i along the cell's axes; gamma = h on a rectangle), so the
field is u_i = sum_alpha (q_i,alpha / 8) h_alpha and every strain term is
beta_i = 1/(8 a_i) times a q times one spatial function: a coordinate x_k
(int over the cell V/3) or a product of two (V/9). On distorted cells
beta_i = |b_i| / sqrt(8) with b the current uniform gradient along the
current axes (|b_i|^2 = 1/(8 a_i^2) on a rectangle). The assumed strain
keeps from this trilinear field:

  twist shears   gamma_ij keeps only its term linear in the third
                 coordinate x_k:
                   gamma_xy = beta_2 q_x2 + beta_1 q_y3   (times zeta)
                   gamma_yz = beta_3 q_y3 + beta_2 q_z1   (times xi)
                   gamma_xz = beta_3 q_x2 + beta_1 q_z1   (times eta)
                 the shears summed across components, as in the field (an
                 exact plate twist or bar torsion is trilinear and carries
                 exactly these); the shear terms linear in the other
                 coordinates are the parasitic shear of bending (the
                 trilinear field lacks the quadratic deflection that
                 cancels them) and are dropped: no shear locking.
  bending pairs  the normal strains varying with x_k come in pairs, in the
                 two directions normal to e_k:
                   zeta: eps_xx = beta_1 q_x3, eps_yy = beta_2 q_y2
                   xi:   eps_yy = beta_2 q_y1, eps_zz = beta_3 q_z3
                   eta:  eps_xx = beta_1 q_x1, eps_zz = beta_3 q_z2
                 eps_kk varying with x_k would need u_k quadratic, which
                 the cell cannot represent, so sigma_kk = 0: plane stress
                 in the pair, modulus E/(1 - nu^2) with its Poisson
                 coupling. A free lateral node relaxes a single bending
                 strain to E (narrow beam); held, it gives the plate value.
                 The plane-stress modulus 2 mu/(1 - nu) stays finite as nu
                 -> 1/2: no volumetric locking.
  mode 4         eps_ii = beta_i q_i4 times the product of the two other
                 coordinates; both lateral strains are unrepresentable, so
                 uniaxial stress, modulus E. This is an ASSUMPTION with no
                 known answer behind it (any modulus between the deviatoric
                 4 mu/3 and E is defensible); its shears are dropped like
                 the parasitic ones.

U = 1/2 int sigma : eps dV = 1/2 q^T K q with K = Bt^T diag(W0) C Bt (Bt: q
-> the 12 strain amplitudes, C: the plane-stress, shear and uniaxial
moduli, W0: the integrals of the squared spatial functions over the
reference cell), block diagonal: three plane-stress pairs, three twist
components coupled through the shears, three mode-4 scalars; positive
definite. Known answers on RECTANGULAR cells of any aspect, exact: plate
twist, bar torsion, spherical and anticlastic plate bending, narrow-beam
bending; the 3 x 3 twist block equals the fully integrated hexahedron's on
a rectangle. On skewed cells, classification in orthogonal corotational
axes is approximate: bending can excite twist terms and raise the plastic
limits. The skew-sensitive formulation requires mesh-specific mechanical
qualification.

History: 12 corotational stress amplitudes S (Kirchhoff type, per reference
volume), not forces. The rate form is S += C Bt dq with dq_i,alpha
= gamma_alpha · (v · e_i) dt, and the generalized forces Q = Bt^T diag(W0)
S and nodal forces f_a = -sum Q_i,alpha gamma_alpha,a e_i come from the
CURRENT geometry. The work of the published forces, int Q · dq = int W0 S
· (C^-1 dS), is then an exact differential: the elastic law is lossless on
any path of the cell's geometry with respect to its own stored energy: the
work of the published forces is the change of 1/2 S^T W0 C^-1 S plus the
dissipation, so the law is passive (a stretch with a stored state injects
nothing; retaining Q instead would re-price it at the stretched stiffness).
It is not hyperelastic: like any rate form, a closed cycle of the cell's
geometry with hourglass motion can leave a different stored state (and the
energy the mesh received is exactly the stored energy it lost). The
corotational frame: the cell's reference axes are the polar rotation of its
centroid Jacobian J0 (columns along xi, eta, zeta); the current axes are R
A0, R the polar rotation of the cell's mean deformation gradient.

Plastic limit. The Cauchy hourglass stress S / J is sampled at 8 points
with coordinates +-2/3: there a single linear mode at the yield value
carries its section's fully plastic resultant (int sigma_y |x_k| dV
= sigma_max V/3 at sigma_max = 3/2 sigma_y; products of two coordinates,
+-4/9, likewise). If the largest von Mises value m exceeds the cell's flow
stress sigma_y, S returns radially: S = chi S_trial, chi = sigma_y / m. The
elastic domain is convex and contains 0; the dissipation stored(S_trial)
- stored(S) = 1/2 (1 - chi^2) S_t^T W0 C^-1 S_t >= 0, exact also when
sigma_y drops. Each single mode's limit is its fully plastic resultant
(exact for a beam with one cell through the depth); the interaction of
combined modes is heuristic. LIMITATION (model scope
HOURGLASS_SATURATION_DECOUPLED_FROM_MEAN_STRESS): the criterion ignores the
cell's mean stress, which the one-point element holds at the centroid only.
Including it would switch the control off in every cell at yield (von Mises
is strictly convex and the hourglass field antisymmetric: some sampling
point always loads), which gives the right collapse load for an even number
of cells through a depth but no hourglass resistance; the price of keeping
resistance is an overshoot of the collapse load with n cells through the
depth: 1 + 1/n for even n (+50 % at 2, +25 % at 4, +12.5 % at 8), 1 + 1/n
- 1/n^2 for odd n (+22 % at 3) in pure uniaxial bending, which makes
bending too strong. The same decoupling acts under combined membrane and
bending: a cell at yield carries the membrane plastic resultant N_p in its
mean stress and the bending one M_p in its hourglass forces at once.
sigma_y -> 0 (melt) frees the modes, consistently with the mean stress,
which then carries no deviatoric stress either. The plastic hourglass work
does not reach the material state (heat, eqp, damage; token
HOURGLASS_DISSIPATION_NOT_IN_MATERIAL_STATE).

The caller in imppy/fem/forces.py supplies material state from
imppy/constitutive/runtime.py. This kernel is undamaged and the caller
publishes s Q with s = activity (1 - D).

History belongs to HourglassRuntime, outside the constitutive staged lanes.
Atomic solver snapshots include it and must restore it before a failed
advance can be retried. Terminal CLI failures instead make the solver
unusable; neither policy permits continuation with stale amplitudes.

Pure arrays: no FEM, no communication.
"""

from typing import Any

import numpy as np
import numpy.typing as npt

# classical mode variables: which local axes (0: xi, 1: eta, 2: zeta) each
# of h1..h3 depends on
MODE_VARIABLES = ((0, 1), (1, 2), (2, 0))
# (direction, mode) of the two normal strains of each bending pair, by the
# coordinate they vary with
BENDING_PAIRS = {
    2: ((0, 2), (1, 1)),  # zeta: eps_xx (q_x3), eps_yy (q_y2)
    0: ((1, 0), (2, 2)),  # xi:   eps_yy (q_y1), eps_zz (q_z3)
    1: ((0, 0), (2, 1)),
}  # eta:  eps_xx (q_x1), eps_zz (q_z2)
# twist shears gamma_ij varying with x_k: k -> ((i, j), ((direction, mode),
# beta axis) of its two terms)
TWIST_SHEARS = {
    2: ((0, 1), (((0, 1), 1), ((1, 2), 0))),  # gamma_xy = beta_2 q_x2 + beta_1 q_y3
    0: ((1, 2), (((1, 2), 2), ((2, 0), 1))),  # gamma_yz = beta_3 q_y3 + beta_2 q_z1
    1: ((0, 2), (((0, 1), 2), ((2, 0), 0))),
}  # gamma_xz = beta_3 q_x2 + beta_1 q_z1
SHEAR_SLOT = {(0, 1): 3, (1, 2): 4, (0, 2): 5}  # stress components xx, yy, zz, xy, yz, xz
# the amplitude slot of each twist shear (by the coordinate it varies
# with): the slot of a twist q
TWIST_SLOT = {
    2: 4 * 0 + 1,
    0: 4 * 1 + 2,
    1: 4 * 2 + 0,
}  # gamma_xy -> q_x2's, gamma_yz -> q_y3's, gamma_xz -> q_z1's
# plastic sampling points: coordinates +-2/3, where a linear stress field
# at the yield value has the fully plastic resultant of its section (int
# sigma_y |x_k| = sigma_max int x_k^2 at sigma_max = 3/2 sigma_y), and
# products of two coordinates +-4/9 (likewise for mode 4: 9/4)
SAMPLE = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], dtype=float) * (
    2.0 / 3.0
)


def classical_basis(reference_corners: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return the (4, 8) classical hourglass vectors at the corners."""
    c = 2.0 * np.asarray(reference_corners, dtype=float) - 1.0
    return np.stack(
        [c[:, 0] * c[:, 1], c[:, 1] * c[:, 2], c[:, 2] * c[:, 0], c[:, 0] * c[:, 1] * c[:, 2]]
    )


def _proper_polar(F: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return the (ne, 3, 3) proper rotation of the polar decomposition.

    Scaled Newton iteration (Higham: R <- (zeta R + R^-T / zeta) / 2,
    zeta = sqrt(|R^-1|_F / |R|_F), closed-form inverses) to machine
    precision for clearly positive det F (by the iteration's own cofactor
    determinant, relative to |F|^3), about 2.5x cheaper than a batched SVD;
    nearly singular or inverted cells, and any iterate that is not finite
    or not proper, take the SVD with the smallest singular direction
    flipped (near |det F| of order eps |F|^3, separate determinant
    evaluations can disagree and Newton can return a nonfinite result or a
    reflection).
    """
    F = np.asarray(F, dtype=float)
    R = np.empty_like(F)
    with np.errstate(
        divide="ignore", invalid="ignore"
    ):  # exactly singular cells: det 0, SVD branch
        _, det = _inverse(F)
    good = det > 1e-14 * np.linalg.norm(F, axis=(1, 2)) ** 3
    if np.any(good):
        X = F[good].copy()
        active = np.arange(len(X))
        for _ in range(30):
            # per-cell convergence: a cell stops on its own change, so its
            # rotation does not depend on the other cells of the batch
            # (bitwise reproducible across partitions and live sets)
            Xa = X[active]
            Xinv, _ = _inverse(Xa)
            zeta = np.sqrt(np.linalg.norm(Xinv, axis=(1, 2)) / np.linalg.norm(Xa, axis=(1, 2)))[
                :, None, None
            ]
            X_new = 0.5 * (zeta * Xa + np.transpose(Xinv, (0, 2, 1)) / zeta)
            change = np.abs(X_new - Xa).max(axis=(1, 2))
            X[active] = X_new
            active = active[~(change < 1e-15)]
            if not len(active):
                break
        R[good] = X
        settled = np.all(np.isfinite(X), axis=(1, 2)) & (np.linalg.det(X) > 0.0)
        settled[active] = False  # still iterating at the cap: not trusted
        if not np.all(settled):
            back = np.flatnonzero(good)[~settled]
            good[back] = False
    if not np.all(good):
        U, _, Vt = np.linalg.svd(F[~good])
        Rb = U @ Vt
        flip = np.linalg.det(Rb) < 0.0
        U[flip, :, 2] *= -1.0
        R[~good] = U @ Vt
    return R


def reference_axes(X: npt.ArrayLike, reference_corners: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return the (ne, 3, 3) reference axes: the polar rotation of J0."""
    c = 2.0 * np.asarray(reference_corners, dtype=float) - 1.0  # +-1
    # trilinear N_a = prod (1 + c_a s)/8 on [-1,1]^3; at the centre
    # dN_a/ds_k = c_ak / 8
    return _proper_polar(np.einsum("eni,nk->eik", np.asarray(X, dtype=float), c / 8.0))


def mean_gradient(
    x: npt.NDArray[np.float64], B0: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return the (ne, 3, 3) mean deformation gradient F of each cell."""
    return np.asarray(np.einsum("eni,enj->eij", x, B0), dtype=np.float64)


def _inverse(F: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], ...]:
    """Return the closed-form batched inverse and determinant of F."""
    C = np.empty_like(F)
    C[:, 0, 0] = F[:, 1, 1] * F[:, 2, 2] - F[:, 1, 2] * F[:, 2, 1]
    C[:, 0, 1] = F[:, 1, 2] * F[:, 2, 0] - F[:, 1, 0] * F[:, 2, 2]
    C[:, 0, 2] = F[:, 1, 0] * F[:, 2, 1] - F[:, 1, 1] * F[:, 2, 0]
    C[:, 1, 0] = F[:, 0, 2] * F[:, 2, 1] - F[:, 0, 1] * F[:, 2, 2]
    C[:, 1, 1] = F[:, 0, 0] * F[:, 2, 2] - F[:, 0, 2] * F[:, 2, 0]
    C[:, 1, 2] = F[:, 0, 1] * F[:, 2, 0] - F[:, 0, 0] * F[:, 2, 1]
    C[:, 2, 0] = F[:, 0, 1] * F[:, 1, 2] - F[:, 0, 2] * F[:, 1, 1]
    C[:, 2, 1] = F[:, 0, 2] * F[:, 1, 0] - F[:, 0, 0] * F[:, 1, 2]
    C[:, 2, 2] = F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0]
    det = F[:, 0, 0] * C[:, 0, 0] + F[:, 0, 1] * C[:, 0, 1] + F[:, 0, 2] * C[:, 0, 2]
    return np.transpose(C, (0, 2, 1)) / det[:, None, None], det


def current_axes(
    x: npt.NDArray[np.float64],
    B0: npt.NDArray[np.float64],
    reference: npt.NDArray[np.float64],
    F: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """Return the corotational axes R A0, R the proper polar rotation of F.

    Objective: a rigid rotation Rr of the current configuration turns them
    into Rr R A0.
    """
    F = mean_gradient(x, B0) if F is None else F
    return _proper_polar(F) @ reference


def local_quantities(
    x: npt.NDArray[np.float64],
    B0: npt.NDArray[np.float64],
    V0: npt.NDArray[np.float64],
    h: npt.NDArray[np.float64],
    axes: npt.NDArray[np.float64],
    F: npt.NDArray[np.float64] | None = None,
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return gamma, volume |det(F)| V0 and |b_i|^2 along the current axes.

    gamma_alpha = h_alpha - sum_i (h_alpha · x_i) b^_i with b^_a = F^-T
    B0_a: the projection of imppy/regncontrol/hourglass.py
    projected_vectors, from one shared F and its closed-form inverse.
    """
    F = mean_gradient(x, B0) if F is None else F
    Finv, J = _inverse(F)
    bhat = B0 @ Finv  # rows: B0_a^T F^-1 = (F^-T B0_a)^T
    hx = np.einsum("mn,eni->emi", h, x)  # h_alpha · x_i
    gamma = h[None, :, :] - hx @ np.transpose(bhat, (0, 2, 1))
    b_local = bhat @ axes  # components along e_xi, e_eta, e_zeta
    b2 = np.einsum("enj,enj->ej", b_local, b_local)
    return gamma, np.abs(J) * V0, b2


def _moduli(
    mu: npt.NDArray[np.float64], nu: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], ...]:
    E = 2.0 * mu * (1.0 + nu)
    return E, E / (1.0 - nu * nu)  # uniaxial, plane stress


def strain_map(b2: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return Bt: hourglass strains q -> the 12 strain amplitudes e."""
    beta = np.sqrt(np.asarray(b2, dtype=float) / 8.0)
    Bt = np.zeros((len(beta), 12, 12))
    for (ia, aa), (ib, ab) in BENDING_PAIRS.values():
        Bt[:, 4 * ia + aa, 4 * ia + aa] = beta[:, ia]
        Bt[:, 4 * ib + ab, 4 * ib + ab] = beta[:, ib]
    for k, (_, ((ta, axa), (tb, axb))) in TWIST_SHEARS.items():
        Bt[:, TWIST_SLOT[k], 4 * ta[0] + ta[1]] = beta[:, axa]
        Bt[:, TWIST_SLOT[k], 4 * tb[0] + tb[1]] = beta[:, axb]
    for i in range(3):
        Bt[:, 4 * i + 3, 4 * i + 3] = beta[:, i]
    return Bt


def moduli_matrix(
    mu: npt.ArrayLike, nu: npt.ArrayLike, inverse: bool = False
) -> npt.NDArray[np.float64]:
    """Return the (ne, 12, 12) moduli C, or the compliance if inverse."""
    mu, nu = np.asarray(mu, dtype=float), np.asarray(nu, dtype=float)
    E, Eps = _moduli(mu, nu)
    C = np.zeros((len(mu), 12, 12))
    diagonal, coupling = (1.0 / E, -nu / E) if inverse else (Eps, nu * Eps)
    for (ia, aa), (ib, ab) in BENDING_PAIRS.values():
        A, B = 4 * ia + aa, 4 * ib + ab
        C[:, A, A] = C[:, B, B] = diagonal
        C[:, A, B] = C[:, B, A] = coupling
    for slot in TWIST_SLOT.values():
        C[:, slot, slot] = 1.0 / mu if inverse else mu
    for i in range(3):
        C[:, 4 * i + 3, 4 * i + 3] = 1.0 / E if inverse else E
    return C


def amplitude_weights(V0: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return the squared-function integrals over the REFERENCE cell."""
    W = np.repeat((np.asarray(V0, dtype=float) / 3.0)[:, None], 12, axis=1)
    W[:, 3::4] /= 3.0
    return W


def stiffness_matrix(
    b2: npt.NDArray[np.float64],
    V0: npt.NDArray[np.float64],
    mu: npt.NDArray[np.float64],
    nu: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Return the elastic hourglass stiffness K = Bt^T diag(W0) C Bt."""
    Bt = strain_map(b2)
    WC = amplitude_weights(V0)[:, :, None] * moduli_matrix(mu, nu)
    return np.transpose(Bt, (0, 2, 1)) @ (
        WC @ Bt
    )  # matmul chain: a 3-operand einsum is ~20x slower


def sampled_stress(
    s: npt.NDArray[np.float64], J: npt.ArrayLike | None = None
) -> npt.NDArray[np.float64]:
    """Return the (ne, 8, 6) hourglass stress at the 8 sampling points."""
    out = np.zeros((len(s), 8, 6))
    for k, ((ia, aa), (ib, ab)) in BENDING_PAIRS.items():
        out[:, :, ia] += s[:, 4 * ia + aa][:, None] * SAMPLE[None, :, k]
        out[:, :, ib] += s[:, 4 * ib + ab][:, None] * SAMPLE[None, :, k]
    for k, ((i, j), _) in TWIST_SHEARS.items():
        out[:, :, SHEAR_SLOT[(i, j)]] += s[:, TWIST_SLOT[k]][:, None] * SAMPLE[None, :, k]
    for i in range(3):
        j, n = [m for m in range(3) if m != i]
        out[:, :, i] += s[:, 4 * i + 3][:, None] * (SAMPLE[:, j] * SAMPLE[:, n])[None, :]
    return out if J is None else out / np.asarray(J, dtype=float)[:, None, None]


def von_mises(s: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the von Mises value of (..., 6) stresses."""
    d = (s[..., 0] - s[..., 1]) ** 2 + (s[..., 1] - s[..., 2]) ** 2 + (s[..., 2] - s[..., 0]) ** 2
    return np.sqrt(0.5 * d + 3.0 * (s[..., 3] ** 2 + s[..., 4] ** 2 + s[..., 5] ** 2))


def cell_geometry(
    x: npt.NDArray[np.float64],
    B0: npt.NDArray[np.float64],
    V0: npt.NDArray[np.float64],
    h: npt.NDArray[np.float64],
    A0: npt.NDArray[np.float64],
    mu: npt.NDArray[np.float64],
    nu: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return (F, axes, gamma, V, b2, Bt, K) of cells at positions x."""
    F = mean_gradient(x, B0)
    axes = current_axes(x, B0, A0, F=F)
    gamma, V, b2 = local_quantities(x, B0, V0, h, axes, F=F)
    Bt = strain_map(b2)
    WC = amplitude_weights(V0)[:, :, None] * moduli_matrix(mu, nu)
    return F, axes, gamma, V, b2, Bt, np.transpose(Bt, (0, 2, 1)) @ (WC @ Bt)


def update(
    S: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
    v: npt.NDArray[np.float64],
    dt: float,
    B0: npt.NDArray[np.float64],
    V0: npt.NDArray[np.float64],
    h: npt.NDArray[np.float64],
    axes: npt.NDArray[np.float64],
    mu: npt.NDArray[np.float64],
    nu: npt.NDArray[np.float64],
    sigma_y: npt.NDArray[np.float64] | None = None,
    F: npt.NDArray[np.float64] | None = None,
    geometry: tuple[npt.NDArray[np.float64], ...] | None = None,
    moduli: tuple[npt.NDArray[np.float64], ...] | None = None,
    diagnostics: dict[Any, Any] | None = None,
) -> tuple[npt.NDArray[np.float64], ...]:
    """Run one rate step of the UNDAMAGED law; return S, f, energies.

    axes (ne, 3, 3): the CURRENT corotational axes (columns). dq_i,alpha
    = gamma_alpha · (v · e_i) dt; the trial amplitudes S_t = S + C Bt dq
    return radially to the plastic limit when sigma_y (ne,) is given
    (elastic otherwise); the generalized forces Q = Bt^T diag(W0) S and f_a
    = -sum_i,alpha Q_i,alpha gamma_alpha,a e_i from the current geometry.
    Stored = 1/2 S^T diag(W0) C^-1 S; work = stored(S_t) - stored(S) (the
    elastic trial path) and plastic = stored(S_t) - stored(S_new), so work
    = stored change + plastic exactly, also when sigma_y drops. geometry,
    when given, is (gamma, V, b2, Bt) at x; moduli, when given, is (C,
    C^-1). diagnostics, when a dict, receives 'return_bias' (ne,): 1/2 (1
    - chi) Q_t · dq, by which the trial-path work exceeds the trapezoid 1/2
    (Q + Q_new) · dq of the returned forces on a plastic step (the work
    booked in numerical_work is the trapezoid of the published force).
    """
    if geometry is None:
        gamma, V, b2 = local_quantities(x, B0, V0, h, axes, F=F)
        Bt = strain_map(b2)
    else:
        gamma, V, b2, Bt = geometry
    C, Cinv = (
        (moduli_matrix(mu, nu), moduli_matrix(mu, nu, inverse=True)) if moduli is None else moduli
    )
    ne = len(V)
    W = amplitude_weights(V0)
    v_local = v @ axes  # (ne, 8, 3) components along the axes
    dq = (np.einsum("emn,enj->ejm", gamma, v_local) * dt).reshape(ne, 12)
    S0 = np.asarray(S, dtype=float).reshape(ne, 12)
    St = S0 + (C @ (Bt @ dq[:, :, None]))[:, :, 0]

    def stored_of(amplitudes: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        strains = (Cinv @ amplitudes[:, :, None])[:, :, 0]
        return np.asarray(0.5 * np.einsum("ea,ea->e", W * amplitudes, strains), dtype=np.float64)

    stored_old, stored_trial = stored_of(S0), stored_of(St)
    chi = np.ones(ne)
    if sigma_y is not None:
        peak = von_mises(sampled_stress(St, J=V / np.asarray(V0, dtype=float))).max(axis=1)
        sy = np.maximum(np.asarray(sigma_y, dtype=float), 0.0)
        over = peak > sy
        chi[over] = sy[over] / peak[over]
    S1 = chi[:, None] * St
    stored = chi * chi * stored_trial
    work = stored_trial - stored_old
    plastic = stored_trial - stored
    if diagnostics is not None:
        Qt = (np.transpose(Bt, (0, 2, 1)) @ (W * St)[:, :, None])[:, :, 0]
        diagnostics["return_bias"] = 0.5 * (1.0 - chi) * np.einsum("ea,ea->e", Qt, dq)
    Q = (np.transpose(Bt, (0, 2, 1)) @ (W * S1)[:, :, None])[:, :, 0].reshape(ne, 3, 4)
    f_local = -np.einsum("ejm,emn->enj", Q, gamma)  # (ne, 8, 3) along the axes
    f = f_local @ np.transpose(axes, (0, 2, 1))
    return S1, f, stored, work, plastic


def largest_eigenvalue(K: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return (ne,) lambda_max of the block-diagonal K, block by block."""
    lam = np.stack([K[:, 4 * i + 3, 4 * i + 3] for i in range(3)], axis=1).max(axis=1)
    for (ia, aa), (ib, ab) in BENDING_PAIRS.values():
        A, B = 4 * ia + aa, 4 * ib + ab
        p, q, r = K[:, A, A], K[:, B, B], K[:, A, B]
        lam = np.maximum(lam, 0.5 * (p + q) + np.sqrt(0.25 * (p - q) ** 2 + r * r))
    twist = [4 * i + a for i, a in ((0, 1), (1, 2), (2, 0))]
    twist_max = np.linalg.eigvalsh(K[:, twist][:, :, twist])[:, -1]
    return np.asarray(np.maximum(lam, twist_max), dtype=np.float64)


def stiffness_bound(
    gamma: npt.NDArray[np.float64], K: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return lambda_max(K) lambda_max(Gamma Gamma^T), a bound of K_hg."""
    gram = gamma @ np.transpose(gamma, (0, 2, 1))
    # the exact eigenvalue: a Gershgorin bound is tight only on near-affine
    # cells and up to 1.5x loose on distorted ones, where the hourglass
    # rows can set the step; 0.9 ms per 600 cells
    return largest_eigenvalue(K) * np.linalg.eigvalsh(gram)[:, -1]
