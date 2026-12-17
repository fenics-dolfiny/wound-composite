"""Opt-in forensic capture; no force, geometry or history decisions.

ContactRuntime owns only an optional observer. This adapter owns all dump
plans, logs and staged arrays, including accepted-step and
collective-retiming metadata.
"""

import os
import pickle
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.fem.fields import as_array

if TYPE_CHECKING:
    from typing import TypeVar

    from imppy.contact.runtime import ContactRuntime

    _Result = TypeVar("_Result")


class CaptureObserver:
    __slots__ = (
        "_capture_lifecycle_mark",
        "_pending_capture",
        "capture",
        "capture_log",
        "run_id",
        "runtime",
    )

    def __init__(self, runtime: "ContactRuntime") -> None:
        self.runtime = runtime
        self.run_id = uuid.uuid4().hex  # serial forensic session only; no numerical consumer
        self.capture: dict[int, tuple[int, ...]] | None = None
        self._pending_capture: tuple[int, dict[str, Any], bytes] | None = None
        self._capture_lifecycle_mark = 0
        self.capture_log: dict[str, Any] = dict(
            written=[],
            failed=[],
            exports=0,
            winners=0,
            hard=0,
            not_global=0,
            bitwise_equal=0,
            nearer=0,
            unsound=0,
            masked_compared=0,
            masked_mismatch=0,
        )

    def before(
        self, step: int, time: float, dt: float, do_viz: bool, deleted: npt.NDArray[np.int64] | None
    ) -> dict[str, Any] | None:
        return self._capture_guard(
            step, "pre", lambda: self._capture_pre(step, time, dt, do_viz, deleted)
        )

    def after(
        self,
        step: int,
        pre: dict[str, Any] | None,
        boundary: dict[str, Any] | None,
        raw: dict[str, Any] | None,
    ) -> None:
        post = (
            None
            if pre is None
            else self._capture_guard(step, "post", lambda: self._capture_post(pre, boundary, raw))
        )
        self._pending_capture = None if post is None else (int(step), *post)

    def take_pending(self) -> tuple[int, dict[str, Any], bytes] | None:
        pending, self._pending_capture = self._pending_capture, None
        return pending

    def consume(
        self,
        step: int,
        pending: tuple[int, dict[str, Any], bytes] | None,
        *,
        recorded: bool,
        terminal: bool,
    ) -> None:
        if recorded and pending is not None and pending[0] == int(step):
            self._capture_guard(
                step, "write", lambda: self._write_capture(step, pending[1], pending[2], terminal)
            )
        if self.runtime.record is not None:
            self._capture_lifecycle_mark = len(self.runtime.record.rows["lifecycle"])

    def stage_retime(self, new_dt: float, step: int) -> tuple[int, dict[str, Any], bytes] | None:
        pending = self._pending_capture
        if pending is not None:
            number, arrays, frozen = pending
            if number != int(step):
                raise RuntimeError("retiming a different step contact capture")
            arrays = dict(arrays)
            arrays["dt"] = np.asarray([new_dt])
            pending = number, arrays, frozen
        return pending

    def _capture_guard(
        self, step: int, phase: str, fn: "Callable[[], _Result]"
    ) -> "_Result | None":
        """Run a capture phase, logging any exception in capture.failed.

        The failed phase returns no result; an already written artifact is
        not rolled back.
        """
        try:
            return fn()
        except Exception as exc:  # reporting only; the run's own errors never pass here
            self.capture_log["failed"].append([int(step), phase, repr(exc)[:400]])
            return None

    def _write_capture(
        self, step: int, arrays: dict[Any, Any], blob: bytes, terminal: bool
    ) -> None:
        """Write the consumed capture's frozen blob (once) and its dump."""
        from imppy.contact import capture as cap

        record = self.runtime.record
        if record is None:
            raise RuntimeError("contact capture requires an active record")
        consumed = int(record.consumed)
        directory = os.path.dirname(record.path)
        rank = record.path.rsplit("rank", 1)[1].split(".")[0]
        frozen, sha = cap.write_frozen(directory, blob)
        arrays = dict(
            arrays,
            consumed=np.asarray([consumed]),
            terminal=np.asarray([bool(terminal)]),
            frozen=np.asarray([os.path.basename(frozen)]),
            frozen_sha=np.asarray([sha]),
            run_id=np.asarray([self.run_id]),
            reference_scale_authority=np.asarray(["reader_recomputed"]),
            frozen_identity_scope=np.asarray(["execution_instance"]),
        )
        name = cap.dump_name(directory, step, consumed, rank, run_id=self.run_id)
        cap.write_dump(name, arrays)
        self._record_capture(step, arrays, name, consumed)

    def _record_capture(
        self, step: int, arrays: dict[str, npt.NDArray[Any]], name: str, consumed: int
    ) -> None:
        """Account for a written dump; failed writes never count."""
        log = self.capture_log
        log["written"].append((int(step), consumed, os.path.basename(name)))
        # the witness's counts over the consumed dumps: per listed node
        # with an engine winner
        for k in range(len(arrays["nodes"])):
            counts, winner = arrays.get(f"w{int(k)}_counts"), arrays.get(f"w{int(k)}_winner")
            if counts is not None and winner is not None and winner[0] >= 0:
                log["winners"] += 1
                for key, value in zip(
                    ("hard", "not_global", "bitwise_equal", "nearer", "unsound"), counts
                ):
                    log[key] += int(value)
        for name in (
            "forward",
            "reverse",
        ):  # compare captured and independently reconstructed masks
            if ("masked_pure_" + name) in arrays and not bool(arrays[f"masked_{name}_none"][0]):
                log["masked_compared"] += 1
                log["masked_mismatch"] += int(
                    not np.array_equal(arrays["masked_" + name], arrays["masked_pure_" + name])
                )
        # flags (capture.node_witness): empty solve set, non-finite solves,
        # Sigma bound failed, no adjacency; the listed nodes that are no
        # slave of a physical pass
        for k in range(len(arrays["nodes"])):
            flags = arrays.get(f"w{int(k)}_flags")
            if flags is not None:
                for key, value in zip(
                    ("empty_solve", "nonfinite_solve", "sigma_failed", "no_adjacency"), flags
                ):
                    log[key] = log.get(key, 0) + int(value)
        log.setdefault("unknown_nodes", [])
        for node, body in zip(arrays["nodes"], arrays["nodes_pass"]):
            if int(body) < 0 and [int(step), int(node)] not in log["unknown_nodes"]:
                log["unknown_nodes"].append([int(step), int(node)])

    def status(self) -> dict[str, Any] | None:
        """Return ContactRuntime.capture_status (None without capture)."""
        pairs = getattr(getattr(self.runtime.cfg, "output", None), "capture", None) or ()
        if not pairs:
            return None
        written = sorted({w[0] for w in self.capture_log["written"]})
        plan = self.capture_plan()
        log = self.capture_log
        return {
            "requested": [[int(s), int(v)] for s, v in pairs],
            "steps": sorted(plan),
            "run_id": self.run_id,
            "reference_scale_authority": "reader_recomputed",
            "engine_reference_identity_measured": False,
            "frozen_identity_scope": "execution_instance",
            "written": [list(w) for w in log["written"]],
            "failed": [list(f) for f in log["failed"]],
            "unknown_nodes": [list(u) for u in log.get("unknown_nodes", [])],
            "flags": {
                k: int(log.get(k, 0))
                for k in ("empty_solve", "nonfinite_solve", "sigma_failed", "no_adjacency")
            },
            "missing_steps": sorted(set(plan) - set(written)),
            "exports": int(log["exports"]),
            # the witness over the consumed dumps: winners witnessed, d2_e
            # < L_f (HARD by derivation), not at the face's certified
            # global minimum, bitwise-equal winners, solved faces certified
            # nearer; the masked sets compared (engine vs pure) and those
            # differing
            "witness": {
                k: int(log[k])
                for k in (
                    "winners",
                    "hard",
                    "not_global",
                    "bitwise_equal",
                    "nearer",
                    "unsound",
                    "masked_compared",
                    "masked_mismatch",
                )
            },
        }

    def capture_plan(self) -> dict[int, tuple[int, ...]]:
        """Map step -> sorted listed nodes: (s, node) at s - 1 and s."""
        if self.capture is None:
            plan: dict[int, set[int]] = {}
            for step, node in (
                getattr(getattr(self.runtime.cfg, "output", None), "capture", None) or ()
            ):
                for s in (int(step) - 1, int(step)):
                    plan.setdefault(s, set()).add(int(node))
            self.capture = {s: tuple(sorted(nodes)) for s, nodes in plan.items()}
        return self.capture

    def _capture_pre(
        self,
        step: int,
        time: float,
        dt: float,
        do_viz: bool,
        deleted: npt.NDArray[np.int64] | None = None,
    ) -> dict[str, Any] | None:
        """Return the pre-evaluation snapshot of a capture step."""
        nodes = self.capture_plan().get(int(step))
        if not nodes or self.runtime.engine is not None or self.runtime.record is None:
            return None
        rows = self.runtime.record.rows["lifecycle"][self._capture_lifecycle_mark :]
        lifecycle = [list(r) for block in rows for r in np.asarray(block, dtype=float)]
        from imppy.contact import capture as cap
        from imppy.contact.setup import surface_generation

        snapshot, exports = cap.read_state(self.runtime.state)
        setup, topo, _ = self.runtime.active_inputs()
        blob, dropped = cap.freeze((self.runtime.cfg, setup, topo))
        cells = self.runtime.cells
        h1 = None
        if self.runtime.cfg.active_cells_mutable:
            if cells.h1 is None:
                raise RuntimeError("mutable cell capture requires the activity field")
            h1 = np.array(as_array(cells.h1.vec), dtype=float)
        return dict(
            step=int(step),
            time=float(time),
            dt=float(dt),
            do_viz=bool(do_viz),
            nodes=nodes,
            snapshot=snapshot,
            exports=exports,
            frozen=blob,
            dropped=dropped,
            lifecycle=lifecycle,
            u=np.array(as_array(self.runtime.displacement.vec), dtype=float),
            v=np.array(as_array(self.runtime.velocity.vec), dtype=float),
            mass=np.array(self.runtime.mass, dtype=float),
            cells_array=(
                None
                if getattr(cells, "array", None) is None
                else np.array(cells.array, dtype=float)
            ),
            h1=h1,
            generation=surface_generation(topo),
            tracker_reset=bool(self.runtime.state.rev_reset_flag[0]),
            cells_deleted=deleted,
        )

    def _capture_post(
        self, pre: dict[str, Any], boundary: dict[str, Any] | None, raw: dict[str, Any] | None
    ) -> tuple[dict[str, npt.NDArray[Any]], bytes]:
        """Return the dump's plain arrays after the evaluation."""
        from imppy.contact import capture as cap
        from imppy.contact.nts import (
            _owner_activity,
            contact_activity_threshold,
            isolated_geometry_stats,
        )
        from imppy.contact.setup import surface_generation

        cfg = self.runtime.cfg
        setup, topo, kernels = self.runtime.active_inputs()
        snapshot, exports = cap.read_state(self.runtime.state)
        n, ref = int(setup.n_verts), np.asarray(setup.ref_coords, dtype=float)
        nn, u = ref.shape[0], pre["u"]
        x = ref.copy()  # nts.compute_node_to_segment_contact's own construction
        x[:, 0] += u[:nn]
        x[:, 1] += u[n : n + nn]
        x[:, 2] += u[2 * n : 2 * n + nn]
        d = cap.topology_arrays(topo, setup)
        cells_array = pre["cells_array"]
        face_act = (
            topo.adjacency is not None
            and bool(cfg.active_cells_mutable)
            and cells_array is not None
        )
        boundary = boundary or {}
        nodes = np.asarray(pre["nodes"], dtype=np.int64)
        nodes_pass = np.full(nodes.shape, -1, dtype=np.int64)
        if setup.reverse_pass:
            nodes_pass[np.isin(nodes, d["plate_slave_nodes"])] = 1
        if setup.forward_pass:
            # Forward ownership takes precedence if a node appears in both
            # sets.
            nodes_pass[np.isin(nodes, d["slave_nodes"])] = 0
        d.update(
            format=np.asarray([cap.FORMAT]),
            step=np.asarray([pre["step"]]),
            time=np.asarray([pre["time"]]),
            dt=np.asarray([pre["dt"]]),
            do_viz=np.asarray([pre["do_viz"]]),
            kernels=np.asarray([kernels.name]),
            nodes=nodes,
            nodes_pass=nodes_pass,
            pass_physical=np.asarray([bool(setup.forward_pass), bool(setup.reverse_pass)]),
            generation=np.asarray([pre["generation"], surface_generation(topo)], dtype=np.int64),
            tracker_reset=np.asarray([pre["tracker_reset"]]),
            exports=np.asarray([pre["exports"], exports]),
            ref=ref,
            x=x,
            u=u,
            v=pre["v"],
            mass=pre["mass"],
            cell_activity=np.zeros(0) if cells_array is None else cells_array,
            h1=np.zeros(0) if pre["h1"] is None else pre["h1"],
            # the evaluation's deleted_cells (the deletion hand-off); [-1]
            # when the lane was not evaluated (None)
            cells_deleted=(
                np.full(1, -1, dtype=np.int64)
                if pre.get("cells_deleted") is None
                else np.asarray(pre["cells_deleted"], dtype=np.int64)
            ),
            plate_face_activity=(
                _owner_activity(cells_array, topo.owner_el_plate[0], "plate master")
                if face_act
                else np.zeros(0)
            ),
            bullet_face_activity=(
                _owner_activity(cells_array, topo.owner_el_bullet[0], "bullet master")
                if face_act
                else np.zeros(0)
            ),
            lifecycle=(
                np.asarray(pre["lifecycle"], dtype=float).reshape(len(pre["lifecycle"]), -1)
                if pre["lifecycle"]
                else np.zeros((0, 13))
            ),  # [step, node, pass, action, ...]
            parameters=np.asarray(
                [
                    cfg.contact.dip_factor_fwd,
                    setup.h_contact,
                    contact_activity_threshold(cfg),
                    cfg.contact.quad_degeneracy_eps,
                    setup.h_min,
                ],
                dtype=float,
            ),
            frozen_dropped=np.asarray(pre["dropped"], dtype=str),
        )
        for key in (
            "masked_forward",
            "masked_reverse",
            "envelope",
            "history_nodes",
            "active_node_mask",
        ):
            value = boundary.get(key)
            d[key] = np.zeros(0) if value is None else np.asarray(value)
            d[key + "_none"] = np.asarray([value is None])
        for kind, rows in (raw or {}).items():
            d["rec_" + kind] = np.asarray(rows, dtype=float)
        d.update(cap.state_arrays(pre["snapshot"], "pre"))
        d.update(cap.state_arrays(snapshot, "post"))
        d["searchable"] = np.asarray(
            [
                cap.searchable(d, int(v), contact_activity_threshold(cfg)) if p == 0 else -1
                for v, p in zip(nodes, d["nodes_pass"])
            ],
            dtype=np.int64,
        )
        d.update(
            isolated_geometry_stats(lambda: cap.witness(d, kernels, cap.witness_parameters(d)))
        )
        state_blob = pickle.dumps(pre["snapshot"], protocol=pickle.HIGHEST_PROTOCOL)
        d["state_pickle"] = np.frombuffer(state_blob, dtype=np.uint8)
        self.capture_log["exports"] += int(pre["exports"]) + int(exports)
        return d, pre["frozen"]
