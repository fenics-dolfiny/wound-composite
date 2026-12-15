"""Per-run contact attribution and host-side energy/evidence accounting.

Force and pair-history updates belong to law.py and state.py. This owner
books completed diagnostics into EnergyTransfers and does not select or
advance a law.
"""

import json
import math
import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from .accounting_guards import transfer_bound

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Literal, TypedDict

    from imppy.config import Config
    from imppy.constitutive.energy import EnergyTransfers
    from imppy.contact.state import ContactStepAccum

    class _OppositeDiagnostics(TypedDict, total=False):
        validity: dict[str, int]
        closest_point: dict[str, int]
        rev_filter: dict[str, int]
        gross_flip: int
        deep: int
        candidate_invalid: int

    class _ReserveBlock(TypedDict):
        tau_ratio_max: float
        tau_cell: int
        flip_v2: int
        flip_v2_rows: Sequence[tuple[int, int, float, float]]


_WORK_CHANNELS = (
    "weight",
    "area",
    "onset",
    "weight_n",
    "weight_t",
    "quadrature_global",
    "quadrature_pair",
)


def _evidence_max(previous: float, current: float) -> float:
    """Keep a nonfinite observation visible past later finite samples."""
    if not math.isfinite(previous):
        return previous
    if not math.isfinite(current):
        return current
    return max(previous, current)


def _check_sweep_deletion_E(diag: dict[str, float]) -> None:
    """Check that the sweep's measured deletion_E is finite and >= 0."""
    x = diag.get("deletion_E")
    if x is not None and not (math.isfinite(float(x)) and float(x) >= 0.0):
        raise RuntimeError(f"the sweep deletion_E {x!r} is not finite and >= 0")


def _checked_friction_update(
    diag: dict[str, float], energy_transfers: "EnergyTransfers"
) -> tuple[float, ...]:
    """Validate completed Coulomb energy before endpoints book channels."""
    friction = float(diag["fric_dD_sum"])
    updated = energy_transfers.fric + friction
    if not math.isfinite(friction) or friction < 0.0 or not math.isfinite(updated):
        raise FloatingPointError("invalid accumulated contact friction energy")
    return friction, updated


def reclassify_topology_return(diag: dict[str, float]) -> None:
    """Count zero-motion tangential return as numerical work."""
    returned = float(diag.get("fric_dD_sum", 0.0))
    if not math.isfinite(returned) or returned < 0.0:
        raise FloatingPointError("invalid zero-motion tangential return energy")
    for key in ("weight_remark", "weight_t_remark", "weight_gross", "weight_t_gross"):
        diag[key] = float(diag.get(key, 0.0)) + returned
    diag["fric_power"] = diag["fric_dD_sum"] = 0.0


# the sweep-only counters of the deletion lane and the lane-1 partition
# (book_surface refuses them)
DELETION_SWEEP_COUNTERS = (
    "deact_deletion_n",
    "deact_delayed_n",
    "deact_undecided_n",
    "deact_firm_n",
    "deact_overlap_rev_n",
    "deact_delayed_rev_n",
    "deact_undecided_rev_n",
    "deact_firm_rev_n",
    "deact_unevaluated_n",
)


@dataclass(slots=True)
class ContactAccounting:
    """Per-run attribution and evidence, apart from physical pair history.

    EnergyTransfers owns aggregate energy channels. These fields attribute
    their contact shares and record events; they are never added a second
    time to the aggregate. Each instance starts with independent
    containers.
    """

    contact_ae_dissip: float = 0.0
    et_flush_cum: float = 0.0
    surface_energy_removed: float = 0.0
    area_remark_cum: float = 0.0
    weight_remark_cum: float = 0.0
    topology_quadrature_cum: float = 0.0
    onset_weight_cum: float = 0.0
    # (PASSIVE split) the onset channel's normal share [J]: >= 0 under
    # contact.overlap_offset
    onset_weight_n_cum: float = 0.0
    # (PASSIVE split) its tangential share [J]: a birth's crossing-slip
    # / friction kinks, either sign
    onset_weight_t_cum: float = 0.0
    offset_max_run: float = 0.0  # (PASSIVE) the run's largest residual offset g0 [m]
    trunc_abs_cum: float = 0.0  # sum over pair-steps of 1/2 |dF · du| [J]
    deact_overlap_cum: int = 0  # sweep releases still penetrating (raw - g0 > 0)
    deact_overlap_passive_cum: int = (
        0  # ... penetrating inside the offset the closure erases (0 < raw <= g0)
    )
    deact_unclassified_cum: int = 0  # ... without a stored normal (or point, unloaded)
    deact_transfer_loaded_cum: int = (
        0  # ... transferred pairs (no stored point) still loaded (fn_prev > 0)
    )
    deact_deletion_cum: int = 0  # sweep releases booked to the deletion loss channel (lane 5)
    deletion_E_cum: float = (
        0.0  # their stored energy [J] (energy_transfers.removed_contact, out of artif)
    )
    deletion_transfer_E_cum: float = (
        0.0  # rebuild removal energy [J]: transferred stick + serial deletion closures
    )
    removed_contact_bookings: int = 0  # the reroutes into removed_contact (the identity's N)
    deact_delayed_cum: int = 0  # lane-1 releases with no not-excluded holder of x_{n-1} (REPORT)
    deact_undecided_cum: int = (
        0  # lane-1 releases not booked only because of undecided holders (REPORT)
    )
    # evaluated unbooked lane-1 releases with certified material (certified
    # live-material support)
    deact_firm_cum: int = 0
    deact_unevaluated_cum: int = (
        0  # eligible releases left unevaluated (each: deletion_measured False)
    )
    deact_overlap_rev_cum: int = 0  # the reverse pass's shares (the partition per pass)
    deact_delayed_rev_cum: int = 0
    deact_undecided_rev_cum: int = 0
    deact_firm_rev_cum: int = 0
    deletion_measured: bool = True  # False once an evaluation did not evaluate the deletion lane
    weight_remark_n_cum: float = 0.0
    weight_remark_t_cum: float = 0.0
    slip_kink_cum: float = 0.0
    transport_loss_cum: float = 0.0
    transport_fallback_n_cum: int = 0
    regrace_n_cum: int = 0
    regrace_Et_cum: float = 0.0
    sep_events_cum: int = 0
    rev_support_rejected_cum: int = 0
    rev_rejected_engaged_cum: int = 0
    fwd_rejected_engaged_cum: int = 0
    hyb_cum: dict = field(
        default_factory=lambda: {"scalar": 0, "batched": 0, "ambiguous": 0, "violation": 0}
    )
    search_cum: dict = field(
        default_factory=lambda: {"global_path": 0, "track_reset": 0, "local_skip_far": 0}
    )
    switch_cum: list = field(default_factory=lambda: [0, 0.0])
    balance_max: list = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    opp_cum: list = field(default_factory=lambda: [0, 0.0, True])
    opp_diag_cum: dict = field(
        default_factory=lambda: {
            "validity": {},
            "gross_flip": 0,
            "closest_point": {},
            "deep": 0,
            "candidate_invalid": 0,
            "rev_filter": {},
        }
    )
    candidate_invalid_cum: int = 0
    face_inverted_cum: list = field(default_factory=lambda: [0])
    validity_cum: dict = field(
        default_factory=lambda: {
            "inverted": 0,
            "undecided": 0,
            "degenerate_el": 0,
            "folded": 0,
            "degenerate": 0,
            "disagreement": 0,
        }
    )
    # the certificate reserve over the run's PHYSICAL passes: the largest
    # tau / EPS_J of an admitted cell, at its vouching certificate's tau
    # (verdict 1 is exactly positive iff < 1; NaN propagates, fail closed)
    # with its step / pass / cell -- measured once a block admitted a cell
    # --, and the owner-centroid flips of verdict-2 owners (a REPORT) with
    # their first rows (step, pass, face, cell, bmin, tau). Immutable
    # values only (a tuple of row tuples): the transaction snapshot keeps
    # its shallow copy (reporting/runtime.py accounting_snapshot).
    reserve_cum: dict = field(
        default_factory=lambda: {
            "measured": False,
            "tau_ratio_max": 0.0,
            "step": -1,
            "pass": None,
            "cell": -1,
            "flip_v2": 0,
            "flip_v2_rows": (),
        }
    )
    rev_rejected_by_cum: dict = field(default_factory=lambda: {"grazing": 0, "cone": 0, "deep": 0})
    deep_tracked_cum: list = field(default_factory=lambda: [0, 0.0])
    onset_toi_cum: list = field(default_factory=lambda: [0, 0, 0.0])
    sep_E_cum: float = 0.0
    phantom_E_max: float = 0.0
    channel_gross_cum: dict = field(default_factory=lambda: dict.fromkeys(_WORK_CHANNELS, 0.0))
    channel_ratio_max: dict = field(default_factory=lambda: dict.fromkeys(_WORK_CHANNELS, 0.0))
    channel_ratio_arg: dict = field(default_factory=lambda: dict.fromkeys(_WORK_CHANNELS, (0, 0.0)))
    fric_dbg: dict = field(
        default_factory=lambda: {"resid_abs_max": 0.0, "resid_net": 0.0, "dD_cum": 0.0}
    )
    overlap_acc_cum: float = 0.0
    overlap_acc_n_cum: int = 0
    contact_quality_stats: dict = field(
        default_factory=lambda: {"pen_ratio_max": 0.0, "accepted_ratio_max": 0.0}
    )
    deep_skip_cum: list = field(default_factory=lambda: [0, 0.0])
    contact_geom_stats: dict = field(default_factory=lambda: {"fd_fail": 0, "row_max": 0.0})
    last_diag: dict = field(
        default_factory=lambda: {
            "stored_contact_energy": 0.0,
            "released_E": 0.0,
            "released_Et": 0.0,
            "area_remark": 0.0,
            "sep_events": 0,
            "sep_E": 0.0,
            "phantom_E": 0.0,
            "rev_support_rejected": 0,
            "rev_rejected_engaged": 0,
            "fwd_rejected_engaged": 0,
            "hyb_scalar": 0,
            "hyb_batched": 0,
            "hyb_ambiguous": 0,
            "hyb_violation": 0,
            "switch": 0,
            "switch_residue": 0.0,
            "balance_force_rel": 0.0,
            "balance_moment_rel": 0.0,
            "balance_moment_n_rel": 0.0,
            "balance_moment_t_rel": 0.0,
            "opposite_overlap_n": 0,
            "opposite_overlap_max": 0.0,
            "opposite_overlap_measured": False,
            "candidate_invalid": 0,
            "face_inverted": 0,
            "validity": {},
            "opposite_diagnostic": {},
            "rev_rejected_by": {"grazing": 0, "cone": 0, "deep": 0},
            "deep_tracked": 0,
            "deep_tracked_max": 0.0,
            "onset_hist": 0,
            "onset_nohist": 0,
            "onset_tau_sum": 0.0,
            "weight_gross": 0.0,
            "area_gross": 0.0,
            "onset_gross": 0.0,
            "weight_n_gross": 0.0,
            "weight_t_gross": 0.0,
            "weight_remark": 0.0,
            "onset_weight": 0.0,
            "weight_n_remark": 0.0,
            "weight_t_remark": 0.0,
            "slip_kink": 0.0,
            "transport_loss": 0.0,
            "transport_fallback_n": 0,
            "regrace_n": 0,
            "regrace_Et": 0.0,
            "dt_pair_min": 1000000000.0,
            "contact_area": 0.0,
            "pen_max": 0.0,
            "tmax": 0.0,
            "n_active": 0,
            "fric_power": 0.0,
            "damp_power": 0.0,
            "damp_work": 0.0,
            "fric_dD_sum": 0.0,
            "fric_smags": None,
            "n_trac_capped": 0,
            "n_pen_warn": 0,
            "overlap_accepted": 0.0,
            "overlap_accepted_n": 0,
            "n_slave_eroded": 0,
            "n_master_eroded": 0,
            "n_bmaster_eroded": 0,
            "n_plate_slave_eroded": 0,
        }
    )

    def accumulate_opposite(self, diagnostics: "_OppositeDiagnostics") -> None:
        group: Literal["validity", "closest_point", "rev_filter"]
        for group in ("validity", "closest_point", "rev_filter"):
            totals = self.opp_diag_cum[group]
            for name, count in (diagnostics.get(group) or {}).items():
                totals[name] = totals.get(name, 0) + int(count)
        key: Literal["gross_flip", "deep", "candidate_invalid"]
        for key in ("gross_flip", "deep", "candidate_invalid"):
            self.opp_diag_cum[key] += int(diagnostics.get(key, 0))

    def book_gross(
        self, diag: dict[str, float], *, step: int, time: float, initial_energy: float
    ) -> None:
        """Gate accepted numerical residues, including closure work.

        Producers exclude the separately priced normal energy of explicit
        material removal from its gross, while retaining absolute closure
        work and energy/force-history inconsistency. Raw signed bookkeeping
        channels still include that energy and are rerouted to
        removed_contact_energy once.
        """
        stored, startup = float(diag.get("stored_contact_energy", 0.0)), abs(float(initial_energy))
        valid_scale = math.isfinite(stored) and stored >= 0.0 and math.isfinite(startup)
        scale = max(stored, 1e-6 * startup) if valid_scale else math.nan
        for channel in self.channel_gross_cum:
            gross = float(diag.get(channel + "_gross", 0.0))
            self.channel_gross_cum[channel] += gross
            if not valid_scale or not math.isfinite(gross) or gross < 0.0:
                ratio = math.inf
            elif scale >= sys.float_info.min:
                ratio = gross / scale
            elif stored > 0.0 or startup > 0.0:
                # A subnormal product can round substantially even when it
                # is nonzero. Normalize before multiplying that small
                # scale; the larger denominator supplies the smaller
                # relative error.
                ratio = min(
                    gross / stored if stored > 0.0 else math.inf,
                    (gross / startup) / 1e-6 if startup > 0.0 else math.inf,
                )
            else:
                ratio = 0.0 if gross == 0.0 else math.inf
            if ratio > self.channel_ratio_max[channel]:
                self.channel_ratio_arg[channel] = (int(step), float(time))
            self.channel_ratio_max[channel] = max(self.channel_ratio_max[channel], ratio)

    def book_reserve(self, reserve: "Mapping[str, _ReserveBlock | None] | None", step: int) -> None:
        """Book one evaluation's certificate-reserve blocks, if any."""
        st = self.reserve_cum
        for pss in ("forward", "reverse"):
            block = None if reserve is None else reserve.get(pss)
            if not block:
                continue
            r, cell = float(block["tau_ratio_max"]), int(block["tau_cell"])
            if (
                cell >= 0
            ):  # every admitted-cell evaluation measures the certificate reserve; -1: none
                st["measured"] = True
                if st["cell"] < 0 or (
                    not np.isnan(st["tau_ratio_max"]) and (np.isnan(r) or r > st["tau_ratio_max"])
                ):
                    st.update(tau_ratio_max=r, step=int(step), cell=cell)
                    st["pass"] = pss
            st["flip_v2"] += int(block["flip_v2"])
            st["flip_v2_rows"] = st["flip_v2_rows"] + tuple(
                (int(step), pss, int(row[0]), int(row[1]), float(row[2]), float(row[3]))
                for row in block["flip_v2_rows"][: max(0, 16 - len(st["flip_v2_rows"]))]
            )

    @staticmethod
    def event_line(diag: dict[str, float], *, phase: str, step: int, time: float) -> str:
        """Return a full-precision boundary trace, not a per-pair claim.

        Inputs are already globally reduced. The transaction owner controls
        publication, so speculative calls and rolled-back closures emit
        nothing.
        """
        channels = (
            "weight_remark",
            "weight_n_remark",
            "weight_t_remark",
            "onset_weight",
            "area_remark",
            "released_E",
            "released_Et",
            "sep_E",
            "stored_contact_energy",
            "weight_gross",
            "weight_n_gross",
            "weight_t_gross",
            "onset_gross",
            "area_gross",
            "switch_residue",
        )
        values = {name: float(diag.get(name, 0.0)) for name in channels}
        values["AE_pair_delta"] = (
            values["weight_remark"] + values["onset_weight"] - values["area_remark"]
        )
        row = dict(phase=phase, step=int(step), time=float(time), **values)
        row.update(
            {
                name: int(diag.get(name, 0))
                for name in ("sep_events", "switch", "onset_hist", "onset_nohist", "n_active")
            }
        )
        return "# CONTACT_EVENT " + json.dumps(row, sort_keys=True, allow_nan=False) + "\n"

    def book_surface(
        self,
        acc: "ContactStepAccum",
        *,
        energy_transfers: "EnergyTransfers",
        step: int,
        time: float,
        initial_energy: float,
        reduced: bool = False,
        deletion_closures: bool = True,
    ) -> dict[str, float]:
        """Book one topology transaction without another force call.

        acc.deletion_E is the stored energy released by explicit material
        removal: transferred pairs' stick springs, and serial rebuild
        closures on dead master owners or slaves with no live incident
        cell. It is rerouted out of artif into
        energy_transfers.removed_contact, like the sweep's lane 5. The
        deletion lane's counters are sweep-only (refused BEFORE anything is
        booked). `reduced` (the distributed rebuild's accumulator, combined
        over the ranks): finite/nonnegative deletion energy is checked
        before and after reduction. For transfer-only closures,
        transfer_bound additionally enforces deletion_E <= released_Et.
        deletion_closures permits the independently validated normal/stick
        losses caused by material deletion, in serial and MPI transactions.
        """
        if any(getattr(acc, name) for name in DELETION_SWEEP_COUNTERS):
            raise RuntimeError("a topology closure carried a deletion-lane classification")
        if not reduced:
            transfer_bound(acc, deletion_closures=deletion_closures)
        elif not (math.isfinite(float(acc.deletion_E)) and float(acc.deletion_E) >= 0.0):
            raise RuntimeError(
                f"the reduced rebuild deletion_E {acc.deletion_E!r} is not finite and >= 0"
            )
        energy_transfers.artif += (
            acc.released_E
            + acc.released_Et
            + acc.weight_remark
            + acc.onset_weight
            - acc.area_remark
        )
        self.contact_ae_dissip += acc.released_E + acc.released_Et
        self.et_flush_cum += acc.released_Et
        self.area_remark_cum += acc.area_remark
        self.weight_remark_cum += acc.weight_remark
        self.onset_weight_cum += acc.onset_weight
        self.weight_remark_n_cum += acc.weight_remark_n
        self.weight_remark_t_cum += acc.weight_remark_t
        self.sep_E_cum += acc.sep_E
        self.sep_events_cum += acc.sep_events
        self.trunc_abs_cum += acc.trunc_abs  # the closures' 1/2 |F_prev · du|
        self.deact_overlap_cum += acc.deact_overlap_n  # zero here by definition: topology closures
        self.deact_overlap_passive_cum += acc.deact_overlap_passive_n  # have no coordinates
        self.deact_unclassified_cum += acc.deact_unclassified_n
        self.deact_transfer_loaded_cum += acc.deact_transfer_loaded_n
        if (
            acc.deletion_E
        ):  # stored normal/stick energy already booked by closure; reroute, never add energy
            energy_transfers.artif -= float(acc.deletion_E)
            energy_transfers.removed_contact += float(acc.deletion_E)
            self.deletion_transfer_E_cum += float(acc.deletion_E)
            self.removed_contact_bookings += 1
        diag = {
            name: getattr(acc, name)
            for name in (
                "weight_remark",
                "onset_weight",
                "area_remark",
                "released_E",
                "released_Et",
                "sep_E",
                "sep_events",
                "weight_gross",
                "area_gross",
                "onset_gross",
            )
        }
        for channel in ("n", "t"):
            diag["weight_" + channel + "_remark"] = getattr(acc, "weight_remark_" + channel)
            diag["weight_" + channel + "_gross"] = getattr(acc, "weight_gross_" + channel)
        # Remaining stored history, not a re-evaluation of the
        # force/potential.
        self.surface_energy_removed += acc.sep_E + acc.released_E + acc.released_Et
        diag["stored_contact_energy"] = max(
            0.0, float(self.last_diag["stored_contact_energy"]) - self.surface_energy_removed
        )
        self.book_gross(diag, step=step, time=time, initial_energy=initial_energy)
        return diag

    def _book_evidence(
        self,
        diag: dict[str, Any],
        *,
        step: int,
        time: float,
        initial_energy: float,
        h_contact: float,
        master_faces: int | None = None,
        n_deleted: int | None = None,
    ) -> None:
        """Merge endpoint evidence once; no physical energy arithmetic."""
        self.weight_remark_n_cum += float(diag.get("weight_n_remark", 0.0))  # (SPLIT, net)
        self.weight_remark_t_cum += float(diag.get("weight_t_remark", 0.0))
        self.slip_kink_cum += float(diag.get("slip_kink", 0.0))  # (ATTRIBUTION)
        self.transport_loss_cum += float(diag.get("transport_loss", 0.0))
        self.transport_fallback_n_cum += int(diag.get("transport_fallback_n", 0))
        self.regrace_n_cum += int(diag.get("regrace_n", 0))  # (counters)
        self.regrace_Et_cum += float(diag.get("regrace_Et", 0.0))
        self.sep_events_cum += int(diag.get("sep_events", 0))
        self.trunc_abs_cum += float(diag.get("trunc_abs", 0.0))
        self.deact_overlap_cum += int(diag.get("deact_overlap_n", 0))
        self.deact_overlap_passive_cum += int(diag.get("deact_overlap_passive_n", 0))
        self.deact_unclassified_cum += int(diag.get("deact_unclassified_n", 0))
        self.deact_transfer_loaded_cum += int(diag.get("deact_transfer_loaded_n", 0))
        self.rev_support_rejected_cum += int(diag.get("rev_support_rejected", 0))
        self.rev_rejected_engaged_cum += int(diag.get("rev_rejected_engaged", 0))
        self.fwd_rejected_engaged_cum += int(diag.get("fwd_rejected_engaged", 0))
        for _hk in self.hyb_cum:
            self.hyb_cum[_hk] += int(diag.get("hyb_" + _hk, 0))
        for _sk in self.search_cum:
            self.search_cum[_sk] += int(diag.get("n_" + _sk, 0))
        self.switch_cum[0] += int(diag.get("switch", 0))
        self.switch_cum[1] += float(diag.get("switch_residue", 0.0))
        self.balance_max[0] = max(self.balance_max[0], float(diag.get("balance_force_rel", 0.0)))
        self.balance_max[1] = max(self.balance_max[1], float(diag.get("balance_moment_rel", 0.0)))
        self.balance_max[2] = max(self.balance_max[2], float(diag.get("balance_moment_n_rel", 0.0)))
        self.balance_max[3] = max(self.balance_max[3], float(diag.get("balance_moment_t_rel", 0.0)))
        self.opp_cum[0] += int(diag.get("opposite_overlap_n", 0))
        self.opp_cum[1] = max(self.opp_cum[1], float(diag.get("opposite_overlap_max", 0.0)))
        self.opp_cum[2] = self.opp_cum[2] and bool(diag.get("opposite_overlap_measured", False))
        opposite = diag.get("opposite_diagnostic")
        if opposite:
            self.accumulate_opposite(opposite)
        self.candidate_invalid_cum += int(diag.get("candidate_invalid", 0))
        self.face_inverted_cum[0] += int(diag.get("face_inverted", 0))
        _val_now: dict[str, int] = diag.get("validity", None) or {}
        # A verdict-2 owner (degenerate_el) masks nothing: it is not a
        # first mask.
        if any(
            int(_val_now.get(_k, 0)) > 0 for _k in ("inverted", "undecided", "folded", "degenerate")
        ) and not any(
            self.validity_cum[_k] > 0 for _k in ("inverted", "undecided", "folded", "degenerate")
        ):
            # the FIRST step the contact certificate masks anything: the
            # attribution of masked owner/face geometry is reported here;
            # the counts are not accepted-pair violations
            print(
                f"[VALIDITY] contact certificate first masks at step {step}, evaluated "
                f"at the state u_n of t={time:.6e}: "
                + ", ".join(
                    f"{_k}={int(_val_now.get(_k, 0))}"
                    for _k in ("inverted", "undecided", "degenerate_el", "folded", "degenerate")
                )
                + (
                    f"; active master faces {master_faces}, deleted elements so far {n_deleted}"
                    if master_faces is not None
                    else "; terminal contact evaluation"
                )
            )
        for _k, _v in _val_now.items():
            self.validity_cum[_k] += int(_v)
        self.book_reserve(diag.get("certificate_reserve", None), step)
        for _k, _v in (diag.get("rev_rejected_by", None) or {}).items():
            self.rev_rejected_by_cum[_k] += int(_v)
        self.deep_tracked_cum[0] += int(diag.get("deep_tracked", 0))
        self.deep_tracked_cum[1] = max(
            self.deep_tracked_cum[1], float(diag.get("deep_tracked_max", 0.0))
        )
        self.onset_toi_cum[0] += int(diag.get("onset_hist", 0))
        self.onset_toi_cum[1] += int(diag.get("onset_nohist", 0))
        self.onset_toi_cum[2] += float(diag.get("onset_tau_sum", 0.0))
        self.sep_E_cum += float(diag.get("sep_E", 0.0))
        self.phantom_E_max = _evidence_max(self.phantom_E_max, float(diag.get("phantom_E", 0.0)))
        self.onset_weight_n_cum += float(diag.get("onset_weight_n", 0.0))  # (PASSIVE split)
        self.onset_weight_t_cum += float(diag.get("onset_weight_t", 0.0))
        self.offset_max_run = _evidence_max(self.offset_max_run, float(diag.get("offset_max", 0.0)))
        self.book_gross(diag, step=step, time=time, initial_energy=initial_energy)
        # Wire the overlap-acceptance policy monitor: the cumulative
        # accepted depth is the policy's own safety metric — it must be
        # << h_contact for the engagement bookkeeping to be trusted.
        _ds_now = int(diag.get("n_deep_skip_fwd", 0))
        self.deep_skip_cum[0] += _ds_now
        self.deep_skip_cum[1] = max(self.deep_skip_cum[1], float(diag.get("deep_skip_max", 0.0)))
        self.overlap_acc_cum += float(diag.get("overlap_accepted", 0.0))
        self.overlap_acc_n_cum += int(diag.get("overlap_accepted_n", 0))
        self.contact_quality_stats["pen_ratio_max"] = _evidence_max(
            self.contact_quality_stats["pen_ratio_max"], float(diag.get("pen_max", 0.0)) / h_contact
        )
        self.contact_quality_stats["accepted_ratio_max"] = _evidence_max(
            self.contact_quality_stats["accepted_ratio_max"],
            float(diag.get("overlap_accepted_max", 0.0)) / h_contact,
        )

    def book_step(
        self,
        diag: dict[str, Any],
        *,
        cfg: "Config",
        energy_transfers: "EnergyTransfers",
        dt: float,
        step: int,
        time: float,
        initial_energy: float,
        h_contact: float,
        master_faces: int,
        n_deleted: int,
    ) -> None:
        """Book the live force call at its original post-position phase."""
        _check_sweep_deletion_E(diag)  # refused before anything is booked
        friction, updated_friction = _checked_friction_update(diag, energy_transfers)
        self.surface_energy_removed = 0.0
        # Book completed dissipation directly: power divided by dt need not
        # roundtrip to that energy. Stick storage remains in
        # stored_contact_energy.
        energy_transfers.fric = updated_friction
        energy_transfers.damp += float(diag.get("damp_work", 0.0))
        # Discarded normal and tangential spring energy is interface
        # absorption, booked into numerical_work and
        # released_contact_energy. Discarded stick storage is not Coulomb
        # sliding work. Assigning it to released_contact_energy preserves
        # the sum friction_dissip + contact_damping_work
        # + released_contact_energy + stored_contact_energy used with
        # W_cont. released_tang_contact_energy reports the cumulative
        # discarded tangential storage.
        energy_transfers.artif += float(diag.get("released_E", 0.0))
        _rel_Et_now = float(diag.get("released_Et", 0.0))
        energy_transfers.artif += _rel_Et_now
        self.et_flush_cum += _rel_Et_now
        # (AREA) Spring energy re-marked by the current-area stiffness is
        # booked with the OPPOSITE sign into numerical_work so
        # accounted_energy_with_contact_storage stays closed. POSITIVE
        # areaRemark IS A SOURCE: r_stiff = 1/2 (fn g_old - fn_prev g_new)
        # reduces to 1/2 kn g_old g_new (A_new - A_old) for the uncapped
        # spring, so positive means the area GREW and the springs gained
        # energy without work. Negative is the sink. Gross residues remain
        # numerical evidence; contact_discrete_work_corr reports the net
        # with the weight and onset channels.
        _remark_now = float(diag.get("area_remark", 0.0))
        energy_transfers.artif -= _remark_now
        self.area_remark_cum += _remark_now
        # Book the combined normal/tangential nodal-versus-scalar work
        # residue.
        _wrem_now = float(diag.get("weight_remark", 0.0))
        energy_transfers.artif += _wrem_now
        self.weight_remark_cum += _wrem_now
        # the crossing interval's trapezoid residue 1/2 fn g_prev (and the
        # tangential one): interface absorption like the weight channel,
        # booked +numerical_work, its gross ungated (r / E_pair = tau / (1
        # - tau) at a first touch by construction); CONTACT_ONSET_DEPTH_
        # EXCEEDED bounds the onset DEPTH (accepted_ratio_max), not this.
        _onset_now = float(diag.get("onset_weight", 0.0))
        energy_transfers.artif += _onset_now
        self.onset_weight_cum += _onset_now
        self._book_deletion(diag, energy_transfers)
        self._book_evidence(
            diag,
            step=step,
            time=time,
            initial_energy=initial_energy,
            h_contact=h_contact,
            master_faces=master_faces,
            n_deleted=n_deleted,
        )
        # Contact-only artificial-energy account for released residuals.
        # Recoverable overlap storage remains in stored_contact_energy and
        # returns during unloading. Both normal and tangential discarded
        # storage contribute.
        self.contact_ae_dissip += float(diag.get("released_E", 0.0)) + _rel_Et_now
        # Optional friction energy observer.
        if cfg.debug.fric_debug:
            # Observer compares booked energy with completed dD.
            # The reporting-only power is not an energy-booking operand.
            _dfd_booked = friction
            _dfd_direct = float(diag.get("fric_dD_sum", 0.0))
            _fr_r = _dfd_booked - _dfd_direct
            self.fric_dbg["resid_abs_max"] = max(self.fric_dbg["resid_abs_max"], abs(_fr_r))
            self.fric_dbg["resid_net"] += _fr_r
            self.fric_dbg["dD_cum"] += _dfd_direct
            if step % 200 == 0 and diag.get("n_active", 0):
                _fr_sm: list[float] = diag.get("fric_smags") or []
                _fr_pct = ""
                if _fr_sm:
                    _fr_sa = np.asarray(_fr_sm, dtype=float)
                    _fr_pct = (
                        f"; |s| p50/p95/p99 = {np.percentile(_fr_sa, 50):.3e}/"
                        f"{np.percentile(_fr_sa, 95):.3e}/"
                        f"{np.percentile(_fr_sa, 99):.3e} m (n={_fr_sa.size})"
                    )
                print(
                    f"  FRICDBG step {step}: dALLFD={_dfd_booked:.6e} J vs "
                    f"sum(dD)={_dfd_direct:.6e} J (resid {_fr_r:+.3e}; run "
                    f"max|resid| {self.fric_dbg['resid_abs_max']:.3e}, "
                    f"net {self.fric_dbg['resid_net']:+.3e}){_fr_pct}; "
                    f"released_tang_contact_energy={self.et_flush_cum:.6e} J"
                )

    def _book_deletion(self, diag: dict[str, float], energy_transfers: "EnergyTransfers") -> None:
        """Reroute the sweep's deletion_E from artif to removed_contact.

        A transferred pair's E_del is booked in two parts: its stick
        springs at the rebuild (book_surface), its normal E_old at its
        lane-5 release. The display channels
        contact_discrete_work_corr / released_contact_energy keep it
        (removed_contact_energy is a part of them). Not measured (MPI:
        None; an evaluation without the deleted list): deletion_measured
        False.
        """
        _del_E = diag.get("deletion_E")  # checked by book_step / book_terminal before any booking
        if _del_E:
            energy_transfers.artif -= float(_del_E)
            energy_transfers.removed_contact += float(_del_E)
            self.deletion_E_cum += float(_del_E)
            self.removed_contact_bookings += 1
        self.deact_deletion_cum += int(diag.get("deact_deletion_n") or 0)
        for name in DELETION_SWEEP_COUNTERS[1:]:  # the partition's counters (None under MPI: 0)
            setattr(
                self,
                name[:-2] + "_cum",
                getattr(self, name[:-2] + "_cum") + int(diag.get(name) or 0),
            )
        if not diag.get("deletion_measured"):
            self.deletion_measured = False

    def book_topology_quadrature(
        self,
        value: float,
        *,
        pair_gross: float,
        energy_transfers: "EnergyTransfers",
        step: int,
        time: float,
        initial_energy: float,
        stored: float,
    ) -> None:
        """Price the unchanged kick's mixed-boundary work, not motion.

        This is a numerical work defect, never friction or removal energy.
        The absolute global correction retains the residue budget. It does
        not bound opposite local errors. The additional pair gross cancels
        complete action/reaction work before taking each episode's
        magnitude. It does not book energy a second time. Action/reaction
        work must cancel before taking this magnitude; absolute nodal work
        is frame dependent and is not an energy-error metric. Raw pair
        motion/event gates remain active.
        """
        value, pair_gross = float(value), float(pair_gross)
        if not math.isfinite(value) or not math.isfinite(pair_gross) or pair_gross < 0.0:
            raise FloatingPointError("non-finite topology force quadrature")
        energy_transfers.artif += value
        self.topology_quadrature_cum += value
        self.book_gross(
            dict(
                quadrature_global_gross=abs(value),
                quadrature_pair_gross=pair_gross,
                stored_contact_energy=stored,
            ),
            step=step,
            time=time,
            initial_energy=initial_energy,
        )

    def book_terminal(
        self,
        diag: dict[str, float],
        *,
        energy_transfers: "EnergyTransfers",
        step: int,
        time: float,
        initial_energy: float,
        h_contact: float,
        report: bool = True,
    ) -> None:
        """Close the final completed interval without a terminal force."""
        _check_sweep_deletion_E(diag)  # refused before anything is booked
        _friction, updated_friction = _checked_friction_update(diag, energy_transfers)
        self.surface_energy_removed = 0.0
        # dD is already an energy; do not multiply a terminal endpoint by
        # dt.
        energy_transfers.fric = updated_friction
        energy_transfers.damp += float(diag.get("damp_work", 0.0))
        _end_En = float(diag.get("released_E", 0.0))
        _end_Et = float(diag.get("released_Et", 0.0))
        energy_transfers.artif += _end_En + _end_Et
        _end_R = float(diag.get("area_remark", 0.0))  # (AREA)
        energy_transfers.artif -= _end_R
        self.area_remark_cum += _end_R
        _end_W = float(diag.get("weight_remark", 0.0))  # (STATE)
        energy_transfers.artif += _end_W
        self.weight_remark_cum += _end_W
        _end_O = float(diag.get("onset_weight", 0.0))
        energy_transfers.artif += _end_O
        self.onset_weight_cum += _end_O
        self._book_deletion(diag, energy_transfers)  # the terminal evaluation's sweep the same
        self._book_evidence(
            diag, step=step, time=time, initial_energy=initial_energy, h_contact=h_contact
        )
        self.contact_ae_dissip += _end_En + _end_Et
        self.et_flush_cum += _end_Et
        if report:
            print(
                "[contact work] closed terminal contact history with actual Delta-u "
                f"(dD={diag.get('fric_dD_sum', 0.0):.6e} J)"
            )


ContactAccounting.__module__ = "imppy.contact.work"
