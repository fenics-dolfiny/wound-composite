"""The CPython cyclic collector's policy during the time loop.

Generation-2 collection visits tracked Python objects. Freezing the startup
heap can reduce repeated traversal during the time loop. Each rank applies
its selected local policy at the same accepted-step boundaries.

Collector actions do not change numerical fields. The schedule is
rank-uniform: every rank reads the same configuration and accepted step
number. This module does not communicate. The driver agrees
setup/restoration errors and scheduled generation-2 collection errors
before the next collective. It calls start() after setup, step(step) after
each accepted step, and end() after the loop. Nonperiodic profiles add no
per-step collection agreement.

    none             CPython's default; nothing is called.
    freeze           start(): gc.collect(), then gc.freeze(). The objects
                     alive at the loop's start move to the permanent
                     generation, which later passes skip; a frozen object
                     that later becomes cyclic garbage is not reclaimed
                     during the loop. end(): gc.unfreeze(), so the run's
                     terminal phase and its exit collect as without a
                     policy.
    freeze_periodic  freeze, and at every runtime.gc_refreeze_steps-th step
                     (step % N == 0): gc.unfreeze(), gc.collect(2),
                     gc.freeze(). That is one deliberate pass over the
                     WHOLE live heap, in lockstep on every rank, reclaiming
                     frozen objects that became garbage and freezing the
                     survivors again. N has no default: it is derived from
                     the measured frozen-garbage rate against a memory
                     budget per rank and configuration refuses the policy
                     without it.
"""

from __future__ import annotations

import gc
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from imppy.config import RuntimeConfig

POLICIES = ("none", "freeze", "freeze_periodic")


class GcPolicy:
    """One rank's collector policy in the time loop (runtime.gc_policy)."""

    __slots__ = ("frozen_at_start", "policy", "refreeze_steps", "refreezes")

    def __init__(self, policy: str, refreeze_steps: int | None = None) -> None:
        if policy not in POLICIES:
            raise ValueError(f"runtime.gc_policy={policy!r} is invalid; choose one of {POLICIES}")
        if policy == "freeze_periodic":
            if (
                not isinstance(refreeze_steps, int)
                or isinstance(refreeze_steps, bool)
                or refreeze_steps < 1
            ):
                raise ValueError(
                    "runtime.gc_policy='freeze_periodic' needs runtime.gc_refreeze_steps,"
                    " an integer "
                    ">= 1 derived from the measured frozen-garbage rate; it has no default"
                )
        elif refreeze_steps is not None:
            raise ValueError(
                f"runtime.gc_refreeze_steps applies only to runtime.gc_policy='freeze_periodic', "
                f"not {policy!r}"
            )
        self.policy = policy
        self.refreeze_steps = refreeze_steps
        self.refreezes = 0
        self.frozen_at_start: int | None = None

    @classmethod
    def from_config(cls, runtime: RuntimeConfig) -> GcPolicy:
        return cls(runtime.gc_policy, runtime.gc_refreeze_steps)

    def start(self) -> None:
        """After setup, right before the time loop's first step."""
        if self.policy != "none":
            gc.collect()
            gc.freeze()
            self.frozen_at_start = gc.get_freeze_count()

    def step(self, step: int) -> None:
        """Refreeze after accepted steps at positive multiples of N."""
        n = self.refreeze_steps
        if n is not None and step > 0 and step % n == 0:
            gc.unfreeze()
            gc.collect(2)
            gc.freeze()
            self.refreezes += 1

    def end(self) -> None:
        """Empty the permanent generation again, right after the loop."""
        if self.policy != "none":
            gc.unfreeze()
