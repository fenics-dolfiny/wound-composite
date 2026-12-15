"""Material hourglass runtime for hexahedra.

ONE CELL, TWO STATES. A dormant cell carries the physical elastic block: 12
Cauchy stress amplitudes S in its corotational frame A beside the centroid
mean stress. At the first step in which the law's own plastic mask fires on
any of the cell's 8 Gauss points of the elastic trial, or on the centroid
itself, checked before the centroid's return, the cell is permanently
promoted: its material moves to the eight points
(material_hourglass_points.step_cells); the centroid keeps the cell-mean
hydrostatic stress (its deviator is masked to zero and it never flows, so
its eqp, omega and D stay zero). The promoted point state is built from the
dormant one: in every elastic state its point stress is the mean plus the
physical modal field:
s_p = s_centroid + A dev(field(S)) A^T and pf_p = tr(field(S)) / 3.

TIME LEVEL. prepare / promotion / step run inside the constitutive update
at (u_n+1, v_n+1/2, dt) with the bundle's kinematics record (F, its polar
rotation R_n+1 and the increment dR = R_n+1 R_n^T). Ddev is the mean
deviatoric material increment divided by dt, not the instantaneous spatial
rate dev(sym(grad_x v)); the frame is A = R_n+1 A0 (one polar, no
accumulation); the trial is committed with the constitutive state. force()
evaluates the committed state at the next force phase with accepted
kinematics (u_n), without another Newton solve or constitutive update. Dead
cells are evaluated on F = I and then zeroed. This phase does not advance
material histories or solve another constitutive problem.

PUBLICATION (internal-force convention, added to the internal force vector,
booked as material work). Promoted: the kernel publishes the centroid's
pressure p_cell (deviator zero, centroid D zero); this adds the mean
remainder a V0 (sigma_bar - p_cell I) Cof(F) B0_a and the hourglass part
f_a = + sum Q_i,alpha gamma_alpha,a e_i, Q = Bt^T W0 (a J S_pub), S_pub the
Gauss fit of (sigma_pub - sigma_bar) in the frame (exactly zero for a
uniform field). Dormant: only the hourglass part of S (the kernel publishes
the centroid's own stress); it is J times 'physical' mode's force -- the
bundle's hypo-Cauchy measure, required for force continuity at promotion.

ENERGY CONVENTION. The stored density per reference volume is J w, where w
is the stress-based density per current volume evaluated by stored(), with
the nominal kappa. The identity d(J w) = J dw + w dJ exposes the
volume-factor contribution. This remains an approximate hypoelastic energy
diagnostic; work_split_residual also includes discrete work quadrature.
Enhanced-mode bookkeeping does not make the energy exactly conjugate to the
stress update.

Kinematics and stiffness retain their explicit reduction order.
Twelve-component matrix-vector and force contractions use batched matrix
products; rounding can depend on the NumPy/BLAS implementation. Operations
are cell-local, with no collective; the caller reduces energies and work
through its existing sums.
"""

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.fem import material_hourglass_points as sp
from imppy.regncontrol import hourglass_physical as hp

if TYPE_CHECKING:
    from typing import TypedDict

    from imppy.constitutive.damage import BlockPartition, ResolvedDamage
    from imppy.constitutive.material import J2Material

# relative margin of the exact promotion pre-screen (far above round-off,
# far below physics)
SCREEN_MARGIN = 1e-9


def local_quantities(
    x: npt.NDArray[np.float64],
    B0: npt.NDArray[np.float64],
    V0: npt.NDArray[np.float64],
    h: npt.NDArray[np.float64],
    axes: npt.NDArray[np.float64],
    F: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], ...]:
    """Compute hourglass_physical.local_quantities in fixed-order sums.

    V is the mean-map volume abs(det(F))*V0, not an integrated cell volume.
    """
    Finv, J = hp._inverse(F)
    bhat = sp.ordered_sum(
        B0[:, :, k : k + 1] * Finv[:, k : k + 1, :] for k in range(3)
    )  # (n, 8, 3) B0 F^-1
    hx = np.stack(
        [sp.ordered_sum(h[m, a] * x[:, a, :] for a in range(8)) for m in range(4)], axis=1
    )  # (n, 4, 3)
    gamma = h[None, :, :] - sp.ordered_sum(
        hx[:, :, k : k + 1] * bhat[:, None, :, k] for k in range(3)
    )
    b_local = sp.ordered_sum(
        bhat[:, :, k : k + 1] * axes[:, None, k : k + 1, :][:, :, 0, :] for k in range(3)
    )  # bhat A
    b2 = sp.ordered_sum(b_local[:, a, :] ** 2 for a in range(8))
    return gamma, np.abs(J) * V0, b2


def hourglass_rates(
    gamma: npt.NDArray[np.float64],
    v: npt.NDArray[np.float64],
    A: npt.NDArray[np.float64],
    dt: float,
) -> npt.NDArray[np.float64]:
    """Return (n, 12) hourglass increments dq_i,alpha in fixed order."""
    v_local = sp._mm(v, A)  # (n, 8, 3) components along the axes
    n = len(v)
    return (
        np.stack(
            [
                sp.ordered_sum(gamma[:, m, a] * v_local[:, a, i] for a in range(8))
                for i in range(3)
                for m in range(4)
            ],
            axis=1,
        ).reshape(n, 12)
        * dt
    )


def matvec12(C: npt.NDArray[np.float64], v: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Cell-local C v for matrices (n, 12, 12) and vectors (n, 12)."""
    return (C @ v[:, :, None])[:, :, 0]


def generalized_forces(
    Bt: npt.NDArray[np.float64], W: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return cell-local Q = Bt^T W for weighted amplitudes W (n, 12)."""
    return (Bt.transpose(0, 2, 1) @ W[:, :, None])[:, :, 0]


def _same_bits(a: npt.ArrayLike, b: npt.ArrayLike) -> npt.NDArray[np.bool_]:
    """Return (n,) cache matches after converting both arrays to float64.

    Signed zeros differ; identical NaN payloads match. This compares
    represented bits, like PreparedKinematics.matches, and is not a
    finite-geometry check.
    """
    a, b = np.ascontiguousarray(a, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)
    same: npt.NDArray[np.bool_] = np.all(
        (a.view(np.uint64) == b.view(np.uint64)).reshape(len(a), -1), axis=1
    )
    return same


def _stiffness_terms() -> tuple[tuple[tuple[Any, ...], ...], ...]:
    """Return the structural nonzeros of WCB = (W0 C) Bt and of K."""
    PB = hp.strain_map(np.ones((1, 3)))[0] != 0.0
    PC = hp.moduli_matrix(np.ones(1), np.full(1, 0.3))[0] != 0.0
    wcb = tuple(
        (i, j, tuple(k for k in range(12) if PC[i, k] and PB[k, j]))
        for i in range(12)
        for j in range(12)
    )
    wcb = tuple(t for t in wcb if t[2])
    PW = np.zeros((12, 12), dtype=bool)
    for i, j, _ in wcb:
        PW[i, j] = True
    kk = tuple(
        (i, j, tuple(k for k in range(12) if PB[k, i] and PW[k, j]))
        for i in range(12)
        for j in range(12)
    )
    return wcb, tuple(t for t in kk if t[2])


_WCB_TERMS, _K_TERMS = _stiffness_terms()


def stiffness_matrix(
    Bt: npt.NDArray[np.float64], WC: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return (n, 12, 12) K = Bt^T (WC Bt) summed over structural nonzeros.

    Non-finite moduli (K_eff 0 or inf, nu = +-1) give NaN rows where the
    dense sums made the eigensolver raise; rows() never sees them (its
    caller passes the nominal kappa) and the step bound rejects non-finite
    rows in its collective phase. ~50 array operations instead of 2 x 144
    ordered sums of 12 terms.
    """
    n = len(Bt)
    WCB = np.zeros((n, 12, 12))
    for i, j, ks in _WCB_TERMS:
        acc = WC[:, i, ks[0]] * Bt[:, ks[0], j]
        for k in ks[1:]:
            acc = acc + WC[:, i, k] * Bt[:, k, j]
        WCB[:, i, j] = acc
    K = np.zeros((n, 12, 12))
    for i, j, ks in _K_TERMS:
        acc = Bt[:, ks[0], i] * WCB[:, ks[0], j]
        for k in ks[1:]:
            acc = acc + Bt[:, k, i] * WCB[:, k, j]
        K[:, i, j] = acc
    return K


if TYPE_CHECKING:

    class GroupDamage(TypedDict):
        params: ResolvedDamage
        weights: npt.NDArray[np.float64]
        lanes: npt.NDArray[np.bool_]
        blocks: None

    class _StepInfo(TypedDict):
        plastic: npt.NDArray[np.float64]
        internal: npt.NDArray[np.float64]
        cells: npt.NDArray[np.int64]
        out: sp.PointResult | None

    class _Kinematics(TypedDict):
        A: npt.NDArray[np.float64]
        gamma: npt.NDArray[np.float64]
        b2: npt.NDArray[np.float64]
        Bt: npt.NDArray[np.float64]
        de: npt.NDArray[np.float64]
        dt: float
        live: npt.NDArray[np.bool_]
        x: npt.NDArray[np.float64]
        F: npt.NDArray[np.float64]


class MaterialHourglass:
    """Rank-owned material-hourglass state of a group of 8-vertex cells."""

    def __init__(
        self,
        *,
        law: "J2Material",
        X: npt.NDArray[np.float64],
        B0: npt.NDArray[np.float64],
        V0: npt.NDArray[np.float64],
        h: npt.NDArray[np.float64],
        A0: npt.NDArray[np.float64],
        damage: "GroupDamage | None" = None,
        failure_counts: npt.NDArray[np.int64] | None = None,
    ) -> None:
        """Store the law, reference arrays, damage and failure counts."""
        n = len(V0)
        self.n = n
        self.law = law
        self.X, self.B0, self.V0, self.h, self.A0 = (
            np.asarray(a, dtype=float) for a in (X, B0, V0, h, A0)
        )
        self.mu = np.asarray(law.mu, dtype=float)
        self.kappa = np.asarray(law.kappa, dtype=float)
        self.nu = (3 * self.kappa - 2 * self.mu) / (2 * (3 * self.kappa + self.mu))
        self.C = hp.moduli_matrix(self.mu, self.nu)
        self.Cinv = hp.moduli_matrix(self.mu, self.nu, inverse=True)
        self.W0 = hp.amplitude_weights(self.V0)
        self.damage = damage
        self.failure_counts = failure_counts
        self.state = dict(
            S=np.zeros((n, 12)),
            promoted=np.zeros(n, dtype=bool),
            A=self.A0.copy(),
            s=np.zeros((n, sp.POINTS, 6)),
            pf=np.zeros((n, sp.POINTS)),
            eqp=np.zeros((n, sp.POINTS)),
            omega=np.zeros((n, sp.POINTS)),
            D=np.zeros((n, sp.POINTS)),
            dbar=np.ones((n, sp.POINTS)),
            r_pub=np.zeros((n, len(sp.ENHANCED))),
            truncated=np.zeros((n, sp.POINTS)),
            # cumulative per-cell evidence of the enhanced Newton: promoted
            # steps, iterations
            cell_steps=np.zeros(n, dtype=np.int64),
            iterations=np.zeros(n, dtype=np.int64),
        )
        self.trial: dict[str, npt.NDArray[Any]] | None = None
        self.kin: _Kinematics | None = None

    # ------------------------ the constitutive phase: kinematics and frame
    def prepare(
        self,
        *,
        x: npt.ArrayLike,
        v: npt.ArrayLike,
        F: npt.ArrayLike,
        R: npt.ArrayLike,
        dt: float,
        live: npt.ArrayLike | None = None,
    ) -> "_Kinematics":
        """Prepare the step's kinematics at (u_n+1, v_n+1/2).

        Sets the frame A = R A0, gamma, b2, Bt and the physical law's
        strain amplitude increments de = Bt dq.
        """
        live = np.ones(self.n, dtype=bool) if live is None else np.asarray(live, dtype=bool)
        F = np.where(live[:, None, None], np.asarray(F, dtype=float), np.eye(3))
        R = np.where(live[:, None, None], np.asarray(R, dtype=float), np.eye(3))
        x = np.where(live[:, None, None], np.asarray(x, dtype=float), self.X)
        v = np.where(live[:, None, None], np.asarray(v, dtype=float), 0.0)
        A = sp._mm(R, self.A0)
        gamma, _V, b2 = local_quantities(x, self.B0, self.V0, self.h, A, F)
        Bt = hp.strain_map(b2)
        dq = hourglass_rates(gamma, v, A, dt)
        de = sp.ordered_sum(Bt[:, :, j] * dq[:, j][:, None] for j in range(12))
        # x and F as the geometry saw them: rows() reuses gamma / b2 of the
        # cells whose inputs are bitwise the same; the arrays it relies on
        # are read-only, so a future in-place write fails loudly instead of
        # serving stale bits
        for a in (A, gamma, b2, x, F):
            a.setflags(write=False)
        self.kin = dict(A=A, gamma=gamma, b2=b2, Bt=Bt, de=de, dt=float(dt), live=live, x=x, F=F)
        return self.kin

    # --------------------- HOOK 1: promotion, before the centroid's return
    def dormant_point_deviator(
        self, s_centroid: npt.ArrayLike, S: npt.NDArray[np.float64], A: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], ...]:
        """Return the dormant point deviator and pressure fluctuation."""
        f = sp.field(S, sp.PHI, sp.COMP)
        tr = (f[:, :, 0] + f[:, :, 1] + f[:, :, 2]) / 3.0
        dev = f.copy()
        dev[:, :, :3] -= tr[:, :, None]
        return np.asarray(s_centroid, dtype=float)[:, None, :] + sp.rotate_voigt(
            dev, A, to_local=False
        ), tr

    def promotion(
        self,
        *,
        s_trial_centroid: npt.NDArray[np.float64],
        allow: npt.NDArray[np.bool_],
        active: npt.NDArray[np.bool_],
        skip: npt.NDArray[np.bool_] | None = None,
        seq_centroid: npt.NDArray[np.float64] | None = None,
    ) -> tuple[npt.NDArray[np.bool_], str | None]:
        """Return (mask, failure or None): the cells to promote this step.

        An exact pre-screen skips the law on cells whose bound
        vm(s_c) + max_p vm(dev field) (vm is a norm and rotation-invariant)
        lies below the static yield by SCREEN_MARGIN. seq_centroid (n,):
        the bundle's OWN trial von Mises of the centroids (the value its
        return will test), used for the centroid lane so the two tests
        agree to the bit. A non-finite trial or a law event is returned as
        a failure, never raised.
        """
        try:
            return self._promotion(s_trial_centroid, allow, active, skip, seq_centroid)
        except Exception as e:  # never raised across ranks: the caller agrees on it
            return np.zeros(
                self.n, dtype=bool
            ), f"material hourglass promotion: {type(e).__name__}: {e}"

    def _promotion(
        self,
        s_trial_centroid: npt.ArrayLike,
        allow: npt.ArrayLike,
        active: npt.ArrayLike,
        skip: npt.ArrayLike | None,
        seq_centroid: npt.ArrayLike | None = None,
    ) -> tuple[npt.NDArray[np.bool_], str | None]:
        st = self.state
        kin = self.kin
        if kin is None:
            raise RuntimeError("prepare kinematics before material hourglass promotion")
        if not (np.isfinite(kin["dt"]) and kin["dt"] > 0.0):
            raise ValueError(
                f"material hourglass promotion requires a finite dt > 0, got {kin['dt']!r}"
            )
        skip = np.zeros(self.n, dtype=bool) if skip is None else np.asarray(skip, dtype=bool)
        cand = (
            ~st["promoted"] & np.asarray(allow, dtype=bool) & np.asarray(active, dtype=bool) & ~skip
        )
        out = np.zeros(self.n, dtype=bool)
        if not np.any(cand):
            return out, None
        idx = np.where(cand)[0]
        s_c = np.asarray(s_trial_centroid, dtype=float)[idx]
        S_trial = st["S"][idx] + matvec12(self.C[idx], kin["de"][idx])
        f = sp.field(S_trial, sp.PHI, sp.COMP)
        trf = (f[:, :, 0] + f[:, :, 1] + f[:, :, 2]) / 3.0
        devf = f.copy()
        devf[:, :, :3] -= trf[:, :, None]
        if not (np.all(np.isfinite(s_c)) and np.all(np.isfinite(devf))):
            bad = idx[~(np.all(np.isfinite(s_c), axis=1) & np.all(np.isfinite(devf), axis=(1, 2)))]
            return (
                out,
                f"material hourglass promotion: non-finite elastic trial on cells {bad.tolist()}",
            )
        kern = self.law.kernels

        def vm(v6: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            return np.sqrt(
                1.5
                * (
                    (v6[..., 0] ** 2 + v6[..., 1] ** 2 + v6[..., 2] ** 2)
                    + 2.0 * (v6[..., 3] ** 2 + v6[..., 4] ** 2 + v6[..., 5] ** 2)
                )
            )

        y0 = self.law.yield_stress(np.zeros(self.n))[idx]
        vm_c = vm(s_c) if seq_centroid is None else np.asarray(seq_centroid, dtype=float)[idx]
        bound = vm_c + vm(devf).max(axis=1)
        near = bound * (1.0 + SCREEN_MARGIN) > y0 * (
            1.0 + 1e-10
        )  # the law's mask: seq > yield (1 + 1e-10)
        if not np.any(near):
            return out, None
        idx, s_c, S_trial, vm_c = idx[near], s_c[near], S_trial[near], vm_c[near]
        s_pts, _ = self.dormant_point_deviator(s_c, S_trial, kin["A"][idx])
        both = np.concatenate(
            [s_pts, s_c[:, None, :]], axis=1
        )  # the 8 points and the centroid: 9 lanes
        s_l = np.ascontiguousarray(both.reshape(-1, 6).T)
        seq9 = sp.von_mises_points(kern, s_l).reshape(len(idx), sp.POINTS + 1)
        seq9[:, sp.POINTS] = vm_c  # the centroid: the bundle's own value
        lanes9 = np.repeat(idx, sp.POINTS + 1)
        law = self._cells_law(lanes9)
        ret = law.hypo_trial(
            s_l,
            np.ascontiguousarray(seq9.reshape(-1)),
            np.zeros(len(lanes9)),
            np.ones(len(lanes9), bool),
            np.ones(len(lanes9), bool),
            dt=kin["dt"],
            use_rate=False,
        )
        if ret.events:
            return (
                out,
                f"material hourglass promotion: the law reported {ret.events} on cells "
                f"{idx.tolist()}",
            )
        out[idx] = ret.mask_pl.reshape(len(idx), sp.POINTS + 1).any(axis=1)
        return out, None

    def _cells_law(self, cell_lanes: npt.NDArray[np.int64]) -> "J2Material":
        """Build a J2Material over lanes, each with its cell's card."""
        from imppy.constitutive.material import J2Material

        law = self.law
        return J2Material(
            law.kernels,
            law.mu[cell_lanes],
            law.kappa[cell_lanes],
            sp.select_parameters(law.strength, cell_lanes),
            law.j_comp_min,
            law.j_min,
        )

    # ----------------------- HOOK 2: the step, after the centroid's return
    def step(
        self,
        *,
        promote: npt.NDArray[np.bool_],
        s_centroid_old: npt.NDArray[np.float64],
        Ddev: npt.NDArray[np.float64],
        dR: npt.NDArray[np.float64],
        p_cell: npt.NDArray[np.float64],
        K: npt.NDArray[np.float64],
        use_rate: bool,
        allow: npt.NDArray[np.bool_],
        active: npt.NDArray[np.bool_],
        J: npt.NDArray[np.float64],
        activity: npt.NDArray[np.float64],
        skip: npt.NDArray[np.bool_] | None = None,
    ) -> "tuple[_StepInfo, None] | tuple[None, str]":
        """Run the step's trial; return (info, failure message or None).

        Inactive cells are skipped too. Skipped cells keep their whole
        state, the frame included. info: plastic (n,) the plastic work [J]
        booked as the bundle books it (V0 J a (1 - D_n) work_density); out
        (step_cells' result) and cells (its rows). A failure (any
        exception, a non-finite dormant update) is RETURNED, the trial
        discarded, the state untouched.
        """
        self.trial = None
        try:
            return self._step(
                promote,
                s_centroid_old,
                Ddev,
                dR,
                p_cell,
                K,
                use_rate,
                allow,
                active,
                J,
                activity,
                skip,
            )
        except Exception as e:  # never raised across ranks: the caller agrees on it
            self.trial = None
            return None, f"material hourglass step: {type(e).__name__}: {e}"

    def _step(
        self,
        promote: npt.NDArray[np.bool_],
        s_centroid_old: npt.NDArray[np.float64],
        Ddev: npt.NDArray[np.float64],
        dR: npt.NDArray[np.float64],
        p_cell: npt.NDArray[np.float64],
        K: npt.NDArray[np.float64],
        use_rate: bool,
        allow: npt.NDArray[np.bool_],
        active: npt.NDArray[np.bool_],
        J: npt.NDArray[np.float64],
        activity: npt.NDArray[np.float64],
        skip: npt.NDArray[np.bool_] | None,
    ) -> "tuple[_StepInfo, None]":
        st, kin = self.state, self.kin
        if kin is None:
            raise RuntimeError("prepare kinematics before the material hourglass step")
        if not (np.isfinite(kin["dt"]) and kin["dt"] > 0.0):
            raise ValueError(f"material hourglass step requires a finite dt > 0, got {kin['dt']!r}")
        n = self.n
        active = np.asarray(active, dtype=bool)
        skip = (np.zeros(n, dtype=bool) if skip is None else np.asarray(skip, dtype=bool)) | ~active
        promote = np.asarray(promote, dtype=bool)
        if np.any(promote & skip):
            raise ValueError(
                f"material hourglass: cells {np.where(promote & skip)[0].tolist()} "
                "promoted while skipped"
            )
        J = np.asarray(J, dtype=float)
        a = np.asarray(activity, dtype=float)
        tr = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()}
        tr["A"] = np.where(skip[:, None, None], st["A"], kin["A"])
        new_prom = promote & ~st["promoted"]
        if np.any(new_prom):  # the promoted point state from the dormant one
            i = np.where(new_prom)[0]
            s_pts, pf = self.dormant_point_deviator(
                np.asarray(s_centroid_old, dtype=float)[i], st["S"][i], st["A"][i]
            )
            tr["s"][i], tr["pf"][i] = s_pts, pf
            tr["eqp"][i] = tr["omega"][i] = tr["D"][i] = 0.0
            tr["dbar"][i] = 1.0
            tr["r_pub"][i] = 0.0  # a dormant cell published no enhanced residual
            tr["promoted"][i] = True
        dorm = ~tr["promoted"] & ~skip
        if np.any(dorm):  # the physical law's elastic block, Cauchy, in the frame
            i = np.where(dorm)[0]
            tr["S"][i] = st["S"][i] + matvec12(self.C[i], kin["de"][i])
            if not np.all(np.isfinite(tr["S"][i])):
                bad = i[~np.all(np.isfinite(tr["S"][i]), axis=1)]
                raise FloatingPointError(f"non-finite dormant amplitudes on cells {bad.tolist()}")
        prom = tr["promoted"] & ~skip
        tr["truncated"] = np.zeros((n, sp.POINTS))
        info: _StepInfo = dict(
            plastic=np.zeros(n), internal=np.zeros(n), out=None, cells=np.where(prom)[0]
        )
        if np.any(prom):
            i = np.where(prom)[0]
            lanes = (i[:, None] * sp.POINTS + np.arange(sp.POINTS)[None, :]).reshape(-1)
            state = dict(
                s=tr["s"][i], pf=tr["pf"][i], eqp=tr["eqp"][i], omega=tr["omega"][i], D=tr["D"][i]
            )
            damage: sp.PointDamage | None = None
            if self.damage is not None:
                damage = dict(
                    params=_select_damage(self.damage["params"], lanes),
                    blocks=_blocks(len(i)),
                    weights=self.damage["weights"][lanes],
                    lanes=self.damage["lanes"][lanes],
                    J=J[i],
                )
            law8 = self._cells_law(np.repeat(i, sp.POINTS))
            out = sp.step_cells(
                law8,
                state,
                Ddev=np.asarray(Ddev, dtype=float)[i],
                dR=np.asarray(dR, dtype=float)[i],
                A=kin["A"][i],
                de=kin["de"][i],
                p_cell=np.asarray(p_cell, dtype=float)[i],
                K=np.asarray(K, dtype=float)[i],
                dt=kin["dt"],
                use_rate=use_rate,
                allow=np.repeat(np.asarray(allow, dtype=bool)[i], sp.POINTS),
                active=np.repeat(active[i], sp.POINTS),
                damage=damage,
            )
            for key in ("s", "pf", "eqp"):
                tr[key][i] = out["state"][key]
            tr["dbar"][i] = out["dbar"]
            if damage is not None:
                tr["omega"][i], tr["D"][i] = out["state"]["omega"], out["state"]["D"]
                tr["truncated"][i] = np.asarray(out["damage_result"].truncated).reshape(
                    len(i), sp.POINTS
                )
            work = sp.point_mean(out["ret"].work_density.reshape(len(i), sp.POINTS) * out["d_n"])
            info["plastic"][i] = (
                self.V0[i] * J[i] * a[i] * work
            )  # J, activity and (1 - D_n), as the bundle
            # the enhanced residual of the PUBLISHED stress (D_n+1 while
            # the Newton solved at D_n): the published work differs from
            # the point work by -1/2 (R_pub,n + R_pub,n+1) · eta (per unit
            # V0) -- a named channel
            tr["r_pub"][i] = out["residual_published"]
            term = sp.ordered_sum(
                (st["r_pub"][i][:, k] + tr["r_pub"][i][:, k]) * out["eta"][:, k]
                for k in range(out["eta"].shape[1])
            )
            info["internal"][i] = -0.5 * self.V0[i] * J[i] * a[i] * term
            tr["cell_steps"][i] += 1
            tr["iterations"][i] += np.asarray(out["iterations"], dtype=np.int64)
            info["out"] = out
        self.trial = tr
        return info, None

    def commit(self) -> None:
        """Accept the trial (the caller's constitutive-step commit)."""
        if self.trial is not None:
            self.state, self.trial = self.trial, None

    # ----------------------------------- the force phase: publication only
    def published(
        self, p_cell: npt.ArrayLike, state: dict[str, Any] | None = None
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
        """Return the promoted cells' published point stress and mask."""
        st = self.state if state is None else state
        sig = np.zeros((self.n, sp.POINTS, 6))
        i = np.where(st["promoted"])[0]
        if len(i):
            d = 1.0 - st["D"][i]
            p = np.asarray(p_cell, dtype=float)[i, None] + st["pf"][i]
            pp = np.maximum(p, 0.0)
            sig[i] = st["s"][i] * d[:, :, None]
            sig[i, :, :3] += (st["dbar"][i] * pp + (p - pp))[:, :, None]
        return sig, st["promoted"].copy()

    def force(
        self,
        *,
        x: npt.ArrayLike,
        F: npt.ArrayLike,
        cofactor: npt.ArrayLike,
        determinant: npt.ArrayLike,
        p_cell: npt.ArrayLike,
        activity: npt.ArrayLike,
    ) -> npt.NDArray[np.float64]:
        """Return the (n, 8, 3) material-hourglass internal force.

        Cells with activity <= 0 contribute zero; their maps use F = I and
        reference positions before evaluation, so deleted geometry is not
        inverted.
        """
        st = self.state
        a = np.asarray(activity, dtype=float)
        live = a > 0.0
        p_cell = np.asarray(p_cell, dtype=float)
        F = np.where(live[:, None, None], np.asarray(F, dtype=float), np.eye(3))
        cof = np.where(live[:, None, None], np.asarray(cofactor, dtype=float), np.eye(3))
        J = np.where(live, np.asarray(determinant, dtype=float), 1.0)
        x = np.where(live[:, None, None], np.asarray(x, dtype=float), self.X)
        a = np.where(live, a, 0.0)
        A = st["A"]
        gamma, _V, b2 = local_quantities(x, self.B0, self.V0, self.h, A, F)
        Bt = hp.strain_map(b2)
        sig, prom = self.published(p_cell)
        f = np.zeros((self.n, 8, 3))
        S_pub = st["S"].copy()  # dormant: the physical law's amplitudes
        i = np.where(prom & live)[0]
        if len(i):
            sig_local = sp.rotate_voigt(sig[i], A[i], to_local=True)
            mean_local = sp.point_mean(sig_local)
            S_pub[i] = (
                sp.conjugate(sig_local - mean_local[:, None, :], sp.PHI, sp.COMP) / sp.FIT[None, :]
            )
            mean = sp.point_mean(sig[i])  # global
            T = sp.voigt_to_tensor(mean, engineering=False)
            T[:, 0, 0] -= p_cell[i]
            T[:, 1, 1] -= p_cell[i]
            T[:, 2, 2] -= p_cell[i]
            P = (a[i] * self.V0[i])[:, None, None] * sp._mm(T, cof[i])
            f[i] += sp.ordered_sum(
                P[:, None, :, k] * self.B0[i][:, :, k][:, :, None] for k in range(3)
            )
        Q = generalized_forces(Bt, self.W0 * (a * J)[:, None] * S_pub).reshape(self.n, 3, 4)
        f_local = np.stack(
            [
                sp.ordered_sum(Q[:, :, m] * gamma[:, m, b][:, None] for m in range(4))
                for b in range(8)
            ],
            axis=1,
        )  # (n, 8, 3): + Q gamma, the internal convention
        f += sp._mm(f_local, np.transpose(A, (0, 2, 1)))
        return np.where(live[:, None, None], f, 0.0)

    # ---------------------------------- energies (the caller reduces them)
    def stored(
        self,
        *,
        p_cell: npt.ArrayLike,
        J: npt.ArrayLike,
        activity: npt.ArrayLike,
        state: dict[str, npt.NDArray[Any]] | None = None,
    ) -> npt.NDArray[np.float64]:
        """Return the (n,) activity-weighted hourglass stored energy [J].

        Zero-weight cells ignore forensic J before products; invalid
        included J yields NaN for the caller's existing agreed
        energy-failure phase.
        """
        st = self.state if state is None else state
        J = np.asarray(J, dtype=float)
        a = np.asarray(activity, dtype=float)
        included = a != 0.0
        invalid = included & (~np.isfinite(J) | (J <= 0.0))
        J = np.where(invalid, np.nan, np.where(included, J, 0.0))
        S = st["S"]
        CS = sp.ordered_sum(self.Cinv[:, :, k] * S[:, k][:, None] for k in range(12))
        e = 0.5 * J * sp.ordered_sum(self.W0[:, k] * S[:, k] * CS[:, k] for k in range(12))
        i = np.where(st["promoted"])[0]
        if len(i):
            d = 1.0 - st["D"][i]
            s = st["s"][i]
            ss = (s[:, :, 0] ** 2 + s[:, :, 1] ** 2 + s[:, :, 2] ** 2) + 2.0 * (
                s[:, :, 3] ** 2 + s[:, :, 4] ** 2 + s[:, :, 5] ** 2
            )
            p = np.asarray(p_cell, dtype=float)[i, None] + st["pf"][i]
            pp = np.maximum(p, 0.0)
            w = d * ss / (4.0 * self.mu[i, None]) + (st["dbar"][i] * pp * pp + (p - pp) ** 2) / (
                2.0 * self.kappa[i, None]
            )
            e[i] = (
                (self.V0[i] / sp.POINTS)
                * J[i]
                * sp.ordered_sum(w[:, p_] for p_ in range(sp.POINTS))
            )
        return a * e

    def damage_release(
        self,
        *,
        p_cell: npt.ArrayLike,
        J: npt.ArrayLike,
        activity: npt.ArrayLike,
        staged: npt.NDArray[np.bool_] | None = None,
    ) -> tuple[float, ...]:
        """Return the damage release and truncated fracture energy [J].

        Zero without damage or without a trial. Only INCLUDED cells
        (activity > 0, not staged) whose points changed are evaluated: a
        deleted or staged cell may keep a finite inverted forensic geometry
        and carries no material energy (the bundle's current_volume_weights
        rule), while an included cell with a non-finite or non-positive J
        is refused. dD is passed raw to the validating damage_dissip (never
        repaired).
        """
        from imppy.constitutive.energy import current_volume_weights

        tr, st = self.trial, self.state
        if self.damage is None or tr is None:
            return 0.0, 0.0
        act = np.asarray(activity, dtype=float)
        included = act > 0.0
        if staged is not None:
            included &= ~np.asarray(staged, dtype=bool)
        # only the cells whose points changed this step: like the bundle,
        # which forms Y only when some dD != 0 (a changed cell was stepped,
        # so never staged nor dead; the included filter is the contract,
        # kept explicit)
        changed = (tr["D"] != st["D"]).any(axis=1) | (tr["truncated"] != 0.0).any(axis=1)
        i = np.where(tr["promoted"] & included & changed)[0]
        if not len(i):
            return 0.0, 0.0
        kern = self.law.kernels
        lanes = (i[:, None] * sp.POINTS + np.arange(sp.POINTS)[None, :]).reshape(-1)
        Jl = np.repeat(
            current_volume_weights(np.asarray(J, dtype=float)[i], np.ones(len(i))), sp.POINTS
        )
        s = tr["s"][i].reshape(-1, 6)
        ss = (s[:, 0] ** 2 + s[:, 1] ** 2 + s[:, 2] ** 2) + 2.0 * (
            s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2
        )
        p = (np.asarray(p_cell, dtype=float)[i, None] + tr["pf"][i]).reshape(-1)
        mu = np.repeat(self.mu[i], sp.POINTS)
        kappa = np.repeat(self.kappa[i], sp.POINTS)
        a_ = Jl * ss / (4.0 * mu)
        bp = Jl * 0.5 * np.maximum(p, 0.0) ** 2 / kappa
        bm = Jl * 0.5 * np.minimum(p, 0.0) ** 2 / kappa
        w = self.damage["weights"][lanes] * np.repeat(act[i], sp.POINTS)
        blocks = _blocks(len(i))
        _, Y = kern.damaged_energy(
            a_, bp, bm, tr["D"][i].reshape(-1), self.damage["weights"][lanes], blocks
        )
        dD = (tr["D"][i] - st["D"][i]).reshape(-1)
        dE, _ = kern.damage_dissip(w, Y, dD)
        trunc = float(np.sum(w * tr["truncated"][i].reshape(-1)))
        return float(dE), trunc

    # -------------------------------------- readers of the committed state
    def field_maxima(self, existing: npt.ArrayLike) -> tuple[float, ...]:
        """Return (vm_max, eqp_max) over the promoted cells in `existing`.

        (0, 0) without such a cell; a non-finite value propagates.
        """
        st = self.state
        i = np.where(st["promoted"] & np.asarray(existing, dtype=bool))[0]
        if not len(i):
            return 0.0, 0.0
        s = st["s"][i]
        vm = np.sqrt(
            1.5
            * (
                (s[..., 0] ** 2 + s[..., 1] ** 2 + s[..., 2] ** 2)
                + 2.0 * (s[..., 3] ** 2 + s[..., 4] ** 2 + s[..., 5] ** 2)
            )
        )
        return float(np.max(vm)), float(np.max(st["eqp"][i]))

    def eqp_crossing(
        self,
        existing: npt.ArrayLike,
        calibration: npt.ArrayLike,
        state: dict[str, npt.NDArray[Any]] | None = None,
    ) -> bool:
        """Check promoted points' eqp against their calibration limit."""
        st = self.state if state is None else state
        i = np.where(st["promoted"] & np.asarray(existing, dtype=bool))[0]
        if not len(i):
            return False
        return bool(np.any(st["eqp"][i] > np.asarray(calibration, dtype=float)[i, None]))

    def cell_mean_eqp(self) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
        """Return every promoted cell and the mean of its 8 points' eqp."""
        st = self.state
        i = np.where(st["promoted"])[0]
        return i, (sp.point_mean(st["eqp"][i]) if len(i) else np.zeros(0))

    def evidence(self, existing: npt.ArrayLike) -> tuple[int, int, int, int]:
        """Return rank-local promoted-cell counts and Newton iterations.

        Newton iterations count from 0 (a cell converged at its first
        evaluation counts 0).
        """
        st = self.state
        return (
            int(np.count_nonzero(st["promoted"] & np.asarray(existing, dtype=bool))),
            int(np.count_nonzero(st["promoted"])),
            int(st["cell_steps"].sum()),
            int(st["iterations"].sum()),
        )

    def damage_counts(self, state: dict[str, Any] | None = None) -> tuple[int, ...]:
        """Count initiated, failed and complete promoted-cell points."""
        from imppy.constitutive.damage import D_COMPLETE, failed_points

        st = self.state if state is None else state
        if self.damage is None:
            return 0, 0, 0
        lanes = self.damage["lanes"].reshape(self.n, sp.POINTS) & st["promoted"][:, None]
        return (
            int(np.count_nonzero((st["omega"] >= 1.0) & lanes)),
            int(
                np.count_nonzero(
                    failed_points(st["D"].reshape(-1)).reshape(self.n, sp.POINTS) & lanes
                )
            ),
            int(np.count_nonzero((st["D"] >= D_COMPLETE) & lanes)),
        )

    def failed_cells(
        self, state: dict[str, npt.NDArray[Any]] | None = None
    ) -> npt.NDArray[np.bool_]:
        """Return the promoted cells the element-failure rule removes."""
        from imppy.constitutive.damage import element_failure, failed_points

        st = self.state if state is None else state
        out = np.zeros(self.n, dtype=bool)
        if self.damage is None:
            return out
        i = np.where(st["promoted"])[0]
        if len(i):
            counts = "all" if self.failure_counts is None else np.asarray(self.failure_counts)[i]
            out[i] = element_failure(
                failed_points(st["D"][i].reshape(-1)), _blocks(len(i)), min_failed_points=counts
            )
        return out

    def rows(
        self,
        *,
        x: npt.ArrayLike,
        F: npt.ArrayLike,
        K_eff: npt.ArrayLike,
        determinant: npt.ArrayLike,
        activity: npt.ArrayLike,
    ) -> npt.NDArray[np.float64]:
        """Return (n,) step-bound rows, an ELASTIC FROZEN-OPERATOR bound.

        Dead cells: 0.
        """
        a = np.asarray(activity, dtype=float)
        live = a > 0.0
        F = np.where(live[:, None, None], np.asarray(F, dtype=float), np.eye(3))
        x = np.where(live[:, None, None], np.asarray(x, dtype=float), self.X)
        K_eff = np.asarray(K_eff, dtype=float)
        gamma, b2 = self._rows_geometry(x, F)
        Bt = hp.strain_map(b2)
        K = stiffness_matrix(Bt, self._rows_moduli(K_eff))
        J = np.where(live, np.asarray(determinant, dtype=float), 1.0)
        elastic = np.maximum(J, 1.0) * hp.stiffness_bound(gamma, K)
        return np.where(live, elastic, 0.0)

    def _rows_geometry(
        self, x: npt.NDArray[np.float64], F: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], ...]:
        """Return (gamma, b2) at (x, F) in the committed frame."""
        A = self.state["A"]
        kin = self.kin
        if kin is None or "x" not in kin or kin["x"].shape != x.shape:
            gamma, _, b2 = local_quantities(x, self.B0, self.V0, self.h, A, F)
            return gamma, b2
        hit = _same_bits(kin["x"], x) & _same_bits(kin["F"], F) & _same_bits(kin["A"], A)
        gamma, b2 = kin["gamma"].copy(), kin["b2"].copy()
        miss = np.flatnonzero(~hit)
        if len(miss):
            g, _, b = local_quantities(
                x[miss], self.B0[miss], self.V0[miss], self.h, A[miss], F[miss]
            )
            gamma[miss], b2[miss] = g, b
        return gamma, b2

    def _rows_moduli(self, K_eff: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return W0 C(mu, nu(K_eff)), kept while K_eff is unchanged."""
        cached: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None = getattr(
            self, "_rows_wc", None
        )
        if (
            cached is not None
            and cached[0].shape == K_eff.shape
            and np.array_equal(cached[0], K_eff)
        ):
            return cached[1]
        nu = (3 * K_eff - 2 * self.mu) / (2 * (3 * K_eff + self.mu))
        WC = self.W0[:, :, None] * hp.moduli_matrix(self.mu, nu)
        WC.setflags(write=False)
        self._rows_wc = (K_eff.copy(), WC)
        return WC

    GEOMETRIC = 3.0 + 2.0 * np.sqrt(3.0)

    def geometric_modulus(
        self, *, determinant: npt.ArrayLike, activity: npt.ArrayLike
    ) -> npt.NDArray[np.float64]:
        """Return the (n,) geometric modulus unseen by the element rows.

        The caller forms the rows w a M |b_k| sum |b| as the bundle does.
        """
        st = self.state
        J = np.asarray(determinant, dtype=float)
        f = sp.field(st["S"], sp.PHI, sp.COMP)
        trf = (f[:, :, 0] + f[:, :, 1] + f[:, :, 2]) / 3.0
        devf = f.copy()
        devf[:, :, :3] -= trf[:, :, None]
        vmf = np.sqrt(
            1.5
            * (
                (devf[..., 0] ** 2 + devf[..., 1] ** 2 + devf[..., 2] ** 2)
                + 2.0 * (devf[..., 3] ** 2 + devf[..., 4] ** 2 + devf[..., 5] ** 2)
            )
        ).max(axis=1)
        prom = st["promoted"]
        pf_max = np.where(prom, np.abs(st["pf"]).max(axis=1), np.abs(trf).max(axis=1))
        dev = np.where(prom, 0.0, self.GEOMETRIC * np.sqrt(2.0 / 3.0) * vmf)
        return np.where(np.asarray(activity, dtype=float) > 0.0, J * (dev + 2.0 * pf_max), 0.0)

    def current_gradient_norms(self, F: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Return (n, 8) |b_a| = |F^-T B0_a|, current gradient norms."""
        Finv, _ = hp._inverse(np.asarray(F, dtype=float))
        bhat = sp.ordered_sum(self.B0[:, :, k : k + 1] * Finv[:, k : k + 1, :] for k in range(3))
        return np.sqrt(bhat[:, :, 0] ** 2 + bhat[:, :, 1] ** 2 + bhat[:, :, 2] ** 2)


def _blocks(ncells: int) -> "BlockPartition":
    from imppy.constitutive import damage as dm

    return dm.block_partition(
        np.arange(ncells + 1) * sp.POINTS, np.full(ncells, sp.POINTS), sp.POINTS * ncells
    )


def _select_damage(params: "ResolvedDamage", lanes: npt.NDArray[np.int64]) -> "ResolvedDamage":
    """Return a ResolvedDamage restricted to the given lanes."""
    from dataclasses import fields

    from imppy.constitutive.damage import ResolvedDamage

    arrays = {}
    for field in fields(params):
        values = getattr(params, field.name)
        if isinstance(values, np.ndarray) and values.shape == (params.n,):
            arrays[field.name] = values[lanes]
    return ResolvedDamage(n=len(lanes), deletion=params.deletion, **arrays)
